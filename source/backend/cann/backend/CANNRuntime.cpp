#include "CANNRuntime.hpp"
#include "CannBackendConfig.hpp"
#include "CANNExecutionBackend.hpp"
#include "CANNNpuDriver.hpp"
#include "CANNRuntimeInternal.hpp"
#include "CANNSocOmcRegistry.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>

#include "core/Macro.h"

namespace MNN {
namespace CANN {

static std::atomic<int> gCachedCompatibleSocIdx{-1};

// -----------------------------------------------------------------------------
// CANNRuntime
// -----------------------------------------------------------------------------

CANNRuntime::CANNRuntime(const Backend::Info& info) : mInfo(info) {
    mOptions = copyCannOptions(info);
    if (!mOptions) {
        mValid = false;
        return;
    }
    mInfo.user = &mOptions->config;
    if (const char* prof = std::getenv("MNN_CANN_PROFILE")) {
        mProfileEnabled = (prof[0] != '\0' && prof[0] != '0');
    }
    if (mOptions->maxKvSeqLen >= 128 && mOptions->maxKvSeqLen <= 32768) {
        mMaxKvSeqLen = static_cast<int>(mOptions->maxKvSeqLen);
    }
    if (const char* maxSeqEnv = std::getenv("MNN_CANN_MAX_SEQ")) {
        int v = std::atoi(maxSeqEnv);
        if (v >= 128 && v <= 32768) {
            mMaxKvSeqLen = v;
        }
    }
    mValid = initVm();
}

CANNRuntime::~CANNRuntime() {
    if (mValid) {
        flush();
        if (mProfileEnabled) {
            logSummary("Destroy");
        }
    }
    shutdownBigDecodePool();
    shutdownStagePool();
    {
        std::lock_guard<std::mutex> lock(mExecMutex);
        mInPagedCpuDecodeTail = false;
        mCpuXCacheValid = false;
    }
    // 1. Release cached resources / KV states / MoE scratch first while static allocator is still alive.
    {
        std::lock_guard<std::mutex> lock(mMoeScratchMutex);
        if (mMoeScratchSlice.valid()) {
            freeKv(mMoeScratchSlice);
        }
    }
    {
        std::lock_guard<std::mutex> lock(mCacheMutex);
        mResourceCache.clear();
    }
    // 2. Tear down MNN BufferAllocators (returns all ION banks to mFreeBanks).
    {
        std::lock_guard<std::mutex> lock(mDynAllocMutex);
        mDynamicParentAllocator.reset();
    }
    {
        std::lock_guard<std::mutex> lock(mKvAllocMutex);
        mKvAllocator.reset();
    }
    {
        std::lock_guard<std::mutex> lock(mStaticAllocMutex);
        for (auto& e : mOverflowStaticBanks) {
            if (e.bank) {
                releaseIonBank(e.bank, IonPoolKind::PagedStatic);
            }
        }
        mOverflowStaticBanks.clear();
        mOverflowStaticBytes = 0;
        mStaticAllocator.reset();
    }
    // 3. Destroy all ION bank NN_Tensors, cmd/status tensors, and VM executors.
    if (mApi && mApi->isLoaded()) {
        {
            std::lock_guard<std::mutex> lock(mBankMutex);
            for (auto& b : mAllBanks) {
                if (b) {
                    if (b->tensor) {
                        mApi->tensorDestroy(&b->tensor);
                    }
                    if (b->isPagedHost && b->hostPtr) {
                        std::free(b->hostPtr);
                    }
                    b->hostPtr = nullptr;
                }
            }
            mNumPhysBanks = 0;
            mStaticPhysBanks.clear();
            mStagingBanks[0] = nullptr;
            mStagingBanks[1] = nullptr;
            mNumStagingSlots.store(0, std::memory_order_relaxed);
            mPagedBankOrder.clear();
            mFreePagedBanks.clear();
            mReservedKvDynBanks.clear();
            mReservedStagingBanks.clear();
            mActiveKvDynBanks = 0;
            mFreeBanks.clear();
            mAllBanks.clear();
        }
        if (mCmdTensor)
            mApi->tensorDestroy(&mCmdTensor);
        if (mStatusTensor)
            mApi->tensorDestroy(&mStatusTensor);
    }
    if (mApi && mApi->isLoaded()) {
        std::lock_guard<std::mutex> lock(mVmMutex);
        for (auto& kv : mVmExecutors) {
            if (kv.second.executor) {
                mApi->executorDestroy(&kv.second.executor);
            }
        }
        mVmExecutors.clear();
    }
}

bool CANNRuntime::registerVmLocked(uint32_t vmKind, const uint8_t* omcData, size_t omcSize,
                                   const char* fileOverride) const {
    auto it = mVmExecutors.find(vmKind);
    if (it != mVmExecutors.end() && it->second.executor != nullptr) {
        return true;
    }

    const uint64_t t0 = nowUs();
    OH_NNCompilation* comp = nullptr;
    if (fileOverride && fileOverride[0]) {
        comp = mApi->constructWithFile(fileOverride);
        MNN_PRINT("[MNN_CANN_VM] Loading VM(kind=%u) from override file: %s\n", vmKind, fileOverride);
    } else if (omcData && omcSize > 0) {
        comp = mApi->constructWithBuffer(omcData, omcSize);
    }
    if (!comp) {
        MNN_ERROR("[MNN_CANN_VM] OH_NNCompilation_Construct failed (vmKind=%u)\n", vmKind);
        return false;
    }

    OH_NN_PerformanceMode perfMode = OH_NN_PERFORMANCE_EXTREME;
    if (mInfo.user && mInfo.user->power == BackendConfig::Power_Low) {
        perfMode = OH_NN_PERFORMANCE_LOW;
    }
    if (const char* pm = std::getenv("MNN_CANN_PERF_MODE")) {
        if (std::strcmp(pm, "extreme") == 0)
            perfMode = OH_NN_PERFORMANCE_EXTREME;
        else if (std::strcmp(pm, "high") == 0)
            perfMode = OH_NN_PERFORMANCE_HIGH;
        else if (std::strcmp(pm, "medium") == 0)
            perfMode = OH_NN_PERFORMANCE_MEDIUM;
        else if (std::strcmp(pm, "low") == 0)
            perfMode = OH_NN_PERFORMANCE_LOW;
    }

    mApi->compilationSetDevice(comp, mDeviceId);
    mApi->compilationSetPerfMode(comp, perfMode);
    mApi->compilationSetPriority(comp, OH_NN_PRIORITY_HIGH);
    if (mApi->hasBandMode()) {
        if (const char* bm = std::getenv("MNN_CANN_BAND_MODE")) {
            int bv = std::atoi(bm);
            if (bv > 0) {
                mApi->setBandMode(comp, bv);
            }
        }
    }

    OH_NN_ReturnCode ret = mApi->compilationBuild(comp);
    if (ret != OH_NN_SUCCESS) {
        MNN_ERROR("[MNN_CANN_VM] OH_NNCompilation_Build failed (vmKind=%u, ret=%d)\n", vmKind, static_cast<int>(ret));
        mApi->compilationDestroy(&comp);
        return false;
    }

    OH_NNExecutor* exec = mApi->executorConstruct(comp);
    mApi->compilationDestroy(&comp);
    if (!exec) {
        MNN_ERROR("[MNN_CANN_VM] OH_NNExecutor_Construct failed (vmKind=%u)\n", vmKind);
        return false;
    }
    if (!mApi->validateVmExecutorContract(exec, static_cast<size_t>(kVmBankSlots + 1), kVmBankBytes,
                                          kVmCmdElems * sizeof(int32_t), 16U * sizeof(uint16_t))) {
        MNN_ERROR("[MNN_CANN_VM] Rejected incompatible OMC ABI contract (vmKind=%u)\n", vmKind);
        mApi->executorDestroy(&exec);
        return false;
    }

    VmExecutorEntry entry;
    entry.executor = exec;
    entry.omcSize = omcSize;
    entry.buildMs = static_cast<double>(nowUs() - t0) / 1000.0;
    mVmExecutors[vmKind] = entry;
    return true;
}

bool CANNRuntime::hasVm(uint32_t vmKind) const {
    std::lock_guard<std::mutex> lock(mVmMutex);
    auto it = mVmExecutors.find(vmKind);
    return it != mVmExecutors.end() && it->second.executor != nullptr;
}

bool CANNRuntime::ensureMoeVm(bool setAsDefault) const {
    if (!mApi || !mValid) {
        return false;
    }
    const uint32_t moeKind = static_cast<uint32_t>(CANNVmKind::MoELlm);
    {
        std::lock_guard<std::mutex> lock(mVmMutex);
        auto it = mVmExecutors.find(moeKind);
        if (it == mVmExecutors.end() || it->second.executor == nullptr) {
            std::string dirOverride;
            const char* overridePath = std::getenv("MNN_CANN_MOE_VM_OMC_PATH");
            if (!overridePath || !overridePath[0]) {
                const std::string resDir =
                    (mOptions && !mOptions->acceleratorResourceDirectory.empty())
                        ? mOptions->acceleratorResourceDirectory
                        : (std::getenv("MNN_CANN_OMC_DIR") ? std::string(std::getenv("MNN_CANN_OMC_DIR"))
                                                           : std::string());
                if (!resDir.empty()) {
                    const std::string sep = (resDir.back() == '/') ? "" : "/";
                    std::string candidate = resDir + sep + "cann_moe_vm.omc";
                    if (fileExistsNonEmpty(candidate)) {
                        dirOverride = candidate;
                        overridePath = dirOverride.c_str();
                    }
                }
            }
            const size_t socIdx = (mActiveSocIdx >= 0 && static_cast<size_t>(mActiveSocIdx) < kCannNumSocBundles)
                                      ? static_cast<size_t>(mActiveSocIdx)
                                      : 0;
            std::vector<uint8_t> moeScratch;
            const uint8_t* moeData = nullptr;
            size_t moeSize = 0;
            if (kCannNumSocBundles > 0) {
                (void)resolveOmcBlobBytes(kCannSocBundles[socIdx].moe, moeScratch, moeData, moeSize);
            }
            bool loaded = false;
            if (overridePath && overridePath[0]) {
                loaded = registerVmLocked(moeKind, nullptr, 0, overridePath);
            }
            if (!loaded && moeData && moeSize > 0) {
                loaded = registerVmLocked(moeKind, moeData, moeSize, nullptr);
            }
            if (!loaded) {
                return false;
            }
            const char* socLabel = (kCannNumSocBundles > 0) ? kCannSocBundles[socIdx].socId : "external";
            MNN_PRINT("[MNN_CANN_VM] Registered MoELlm VM (%s): omc=%zu B build=%.2f ms\n", socLabel,
                      mVmExecutors[moeKind].omcSize, mVmExecutors[moeKind].buildMs);
        }
    }
    if (setAsDefault) {
        mDefaultVmKind.store(moeKind, std::memory_order_relaxed);
    }
    return true;
}

bool CANNRuntime::shouldUseW8A8(const char* externalPath, int K, int N, bool isNativeInt8,
                                bool isAsymmetricInt4) const {
    if (!mValid || K < 128 || K > 16384 || (K % 128) != 0 || N < 16 || N > 32768 || (N % 16) != 0) {
        return false;
    }
    if (hasVm(static_cast<uint32_t>(CANNVmKind::MoELlm))) {
        return false;
    }
    if (const char* env = std::getenv("MNN_CANN_W8A8")) {
        if (env[0] == '0') {
            return false;
        }
        if (env[0] == '1') {
            return true;
        }
        if (env[0] == '2') {
            return (K <= 2048);
        }
    }
    if (isNativeInt8) {
        return true;
    }
    // Preserve exact Block-64 asymmetric zero-points & scales on narrow recurrent gate projections (e.g. N=16 a/b
    // gates).
    if (isAsymmetricInt4 && N < 64) {
        return false;
    }
    if (!externalPath || !externalPath[0]) {
        return false;
    }
    static std::mutex sSizeMutex;
    static std::unordered_map<std::string, uint64_t> sExtFileBytes;
    uint64_t extBytes = 0;
    {
        std::lock_guard<std::mutex> lock(sSizeMutex);
        auto it = sExtFileBytes.find(externalPath);
        if (it != sExtFileBytes.end()) {
            extBytes = it->second;
        } else {
            struct stat st{};
            if (::stat(externalPath, &st) == 0 && st.st_size > 0) {
                extBytes = static_cast<uint64_t>(st.st_size);
            }
            sExtFileBytes.emplace(externalPath, extBytes);
        }
    }
    // Auto-enable direct W8A8 MMAD.s8 for <= 560 MiB 4-bit dense models (Qwen3-0.6B, Qwen3.5-0.8B):
    // runs Prefill at 9.83 TOPS with zero INT4 unpack AND Decode on zero-stall M=1 Cube Streaming GEMV!
    if (extBytes > 0 && extBytes <= 560ULL * 1024ULL * 1024ULL) {
        return true;
    }
    return false;
}

bool CANNRuntime::shouldUseW4A8(int K, int N, bool fuseSwiGLU) const {
    if (!mValid || K < 128 || K > 16384 || (K % 128) != 0 || N < 16 || N > 32768 || (N % 16) != 0) {
        return false;
    }
    if (fuseSwiGLU && K > 3072) {
        return false;
    }
    if (const char* env = std::getenv("MNN_CANN_W4A8")) {
        if (env[0] == '0') {
            return false;
        }
        if (env[0] == '1') {
            return true;
        }
    }
    // For K <= 1024, OP 2 (W4A16) already caches 256 KB FP16 weights in L1 (reuseB1) with hardware Nd2Nz (0 Pass-A
    // quant). For 1024 < K <= 16384 (including K-slabbed down_proj K=3584/6144/9216 & out_proj K=4096), W4A8 runs
    // on 9.83 TOPS MMAD.s8!
    return (K > 1024 && N >= 512);
}

CANNMemSlice CANNRuntime::getMoeScratchSlice() const {
    std::lock_guard<std::mutex> lock(mMoeScratchMutex);
    if (!mMoeScratchSlice.valid()) {
        constexpr size_t kMoeScratchBytes = 2ULL * 1024ULL * 1024ULL; // 2 MiB reusable Prefill scratch
        mMoeScratchSlice = allocKv(kMoeScratchBytes, kVmAlignBytes);
    }
    return mMoeScratchSlice;
}

bool CANNRuntime::initVm() {
    mApi.reset(new NNRtVmApi());
    const std::string runtimeLibDir = mOptions ? mOptions->runtimeLibraryDirectory : std::string();
    if (!mApi->load(/*quiet=*/false, runtimeLibDir)) {
        if (mOptions) {
            mOptions->report(MNN_CANN_STAGE_RUNTIME, NO_EXECUTION,
                             "Neither OHOS NNRt nor HiAI HCL runtime library is available on device");
        }
        return false;
    }

    const size_t* devIds = nullptr;
    uint32_t devCount = 0;
    OH_NN_ReturnCode ret = mApi->getAllDevicesID(&devIds, &devCount);
    if (ret != OH_NN_SUCCESS || !devIds || devCount == 0) {
        MNN_ERROR("[MNN_CANN_VM] No NNRt device found (ret=%d, count=%u)\n", static_cast<int>(ret), devCount);
        if (mOptions) {
            mOptions->report(MNN_CANN_STAGE_RUNTIME, NO_EXECUTION, "No Kirin NPU device found",
                             static_cast<int64_t>(ret));
        }
        return false;
    }

    const char* targetDevName = std::getenv("MNN_CANN_DEVICE_NAME");
    bool foundDev = false;
    std::string chosenName;
    for (uint32_t i = 0; i < devCount; ++i) {
        const char* name = nullptr;
        if (mApi->getDeviceName(devIds[i], &name) == OH_NN_SUCCESS && name) {
            std::string s(name);
            if (targetDevName && targetDevName[0]) {
                if (s == targetDevName) {
                    mDeviceId = devIds[i];
                    chosenName = s;
                    foundDev = true;
                    break;
                }
            } else if (s.find("HIAI") != std::string::npos || s.find("NPU") != std::string::npos) {
                mDeviceId = devIds[i];
                chosenName = s;
                foundDev = true;
                break;
            }
        }
    }
    if (!foundDev) {
        mDeviceId = devIds[0];
        const char* name = nullptr;
        if (mApi->getDeviceName(mDeviceId, &name) == OH_NN_SUCCESS && name) {
            chosenName = name;
        }
    }

    const char* prefillOverrideEnv = std::getenv("MNN_CANN_VM_OMC_PATH");
    const char* decodeOverrideEnv = std::getenv("MNN_CANN_DECODE_VM_OMC_PATH");
    const char* omcDirEnv = std::getenv("MNN_CANN_OMC_DIR");
    const std::string configuredResDir = (mOptions && !mOptions->acceleratorResourceDirectory.empty())
                                             ? mOptions->acceleratorResourceDirectory
                                             : ((omcDirEnv && omcDirEnv[0]) ? std::string(omcDirEnv) : std::string());
    std::string dirPrefillPath;
    std::string dirDecodePath;
    if (!configuredResDir.empty()) {
        const std::string sep = (configuredResDir.back() == '/') ? "" : "/";
        std::string p0 = configuredResDir + sep + "cann_prefill_vm.omc";
        std::string p1 = configuredResDir + sep + "cann_decode_vm.omc";
        if (fileExistsNonEmpty(p0))
            dirPrefillPath = p0;
        if (fileExistsNonEmpty(p1))
            dirDecodePath = p1;
    }
    const char* prefillOverridePath = (prefillOverrideEnv && prefillOverrideEnv[0])
                                          ? prefillOverrideEnv
                                          : (dirPrefillPath.empty() ? nullptr : dirPrefillPath.c_str());
    const char* decodeOverridePath = (decodeOverrideEnv && decodeOverrideEnv[0])
                                         ? decodeOverrideEnv
                                         : (dirDecodePath.empty() ? nullptr : dirDecodePath.c_str());

    const uint32_t coreKind = static_cast<uint32_t>(CANNVmKind::CoreLlm);
    const uint32_t decodeKind = static_cast<uint32_t>(CANNVmKind::DecodeLlm);
    double decodeBuildMs = 0.0;
    size_t loadedPrefillBytes = 0;
    size_t loadedDecodeBytes = 0;
    std::string selectedSocLabel = "override";

    {
        std::lock_guard<std::mutex> lock(mVmMutex);
        bool pairLoaded = false;

        // 1. External resource directory (`acceleratorResourceDirectory` / `MNN_CANN_OMC_DIR`) or hotfix override:
        if ((prefillOverridePath && prefillOverridePath[0]) || (decodeOverridePath && decodeOverridePath[0])) {
            std::vector<uint8_t> pfScratch, dcScratch;
            const uint8_t* pfPtr = nullptr;
            const uint8_t* dcPtr = nullptr;
            size_t pfSz = 0, dcSz = 0;
            const size_t defIdx =
                (gCachedCompatibleSocIdx.load(std::memory_order_relaxed) >= 0 &&
                 static_cast<size_t>(gCachedCompatibleSocIdx.load(std::memory_order_relaxed)) < kCannNumSocBundles)
                    ? static_cast<size_t>(gCachedCompatibleSocIdx.load(std::memory_order_relaxed))
                    : 0;
            if (kCannNumSocBundles > 0) {
                (void)resolveOmcBlobBytes(kCannSocBundles[defIdx].prefill, pfScratch, pfPtr, pfSz);
                (void)resolveOmcBlobBytes(kCannSocBundles[defIdx].decode, dcScratch, dcPtr, dcSz);
            }
            if (registerVmLocked(coreKind, pfPtr, pfSz, prefillOverridePath) &&
                registerVmLocked(decodeKind, dcPtr, dcSz, decodeOverridePath)) {
                mActiveSocIdx = static_cast<int>(defIdx);
                loadedPrefillBytes = mVmExecutors[coreKind].omcSize;
                loadedDecodeBytes = mVmExecutors[decodeKind].omcSize;
                pairLoaded = true;
            } else {
                auto itC = mVmExecutors.find(coreKind);
                if (itC != mVmExecutors.end() && itC->second.executor) {
                    mApi->executorDestroy(&itC->second.executor);
                }
                mVmExecutors.erase(coreKind);
                mVmExecutors.erase(decodeKind);
                MNN_PRINT("[MNN_CANN_VM] External/override OMC rejected on %s, falling back to embedded SoC bundles\n",
                          chosenName.c_str());
            }
        }

        // 2. Multi-SoC embedded `.omc` bundle auto-router (zero model whitelist maintenance):
        //    Order embedded bundles by OS SoC hint, then verify exact DaVinci ISA match via NNRt/HiAI Build!
        if (!pairLoaded) {
            const std::string socHint = detectDeviceSocHint(chosenName);
            const std::vector<size_t> candOrder =
                buildSocCandidateOrder(socHint, gCachedCompatibleSocIdx.load(std::memory_order_relaxed));

            // Prioritize any candidate passing fast HMS_HiAICompatibility_CheckFromBuffer (when available)
            std::vector<size_t> orderedTry;
            orderedTry.reserve(candOrder.size());
            std::vector<size_t> deferredTry;
            for (size_t idx : candOrder) {
                std::vector<uint8_t> tmp;
                const uint8_t* ptr = nullptr;
                size_t sz = 0;
                if (!resolveOmcBlobBytes(kCannSocBundles[idx].prefill, tmp, ptr, sz)) {
                    continue;
                }
                if (mApi->fastCheckBufferCompatHint(ptr, sz) == 1) {
                    orderedTry.push_back(idx);
                } else {
                    deferredTry.push_back(idx);
                }
            }
            for (size_t idx : deferredTry) {
                orderedTry.push_back(idx);
            }

            for (size_t idx : orderedTry) {
                const CannSocVmBundle& bundle = kCannSocBundles[idx];
                std::vector<uint8_t> pfScratch, dcScratch;
                const uint8_t* pfPtr = nullptr;
                const uint8_t* dcPtr = nullptr;
                size_t pfSz = 0, dcSz = 0;
                if (!resolveOmcBlobBytes(bundle.prefill, pfScratch, pfPtr, pfSz) ||
                    !resolveOmcBlobBytes(bundle.decode, dcScratch, dcPtr, dcSz)) {
                    continue;
                }
                if (registerVmLocked(coreKind, pfPtr, pfSz, nullptr) &&
                    registerVmLocked(decodeKind, dcPtr, dcSz, nullptr)) {
                    mActiveSocIdx = static_cast<int>(idx);
                    gCachedCompatibleSocIdx.store(mActiveSocIdx, std::memory_order_relaxed);
                    loadedPrefillBytes = pfSz;
                    loadedDecodeBytes = dcSz;
                    selectedSocLabel = std::string(bundle.socId) + "/" + bundle.archTag;
                    pairLoaded = true;
                    break;
                }
                auto itC = mVmExecutors.find(coreKind);
                if (itC != mVmExecutors.end() && itC->second.executor) {
                    mApi->executorDestroy(&itC->second.executor);
                }
                auto itD = mVmExecutors.find(decodeKind);
                if (itD != mVmExecutors.end() && itD->second.executor) {
                    mApi->executorDestroy(&itD->second.executor);
                }
                mVmExecutors.erase(coreKind);
                mVmExecutors.erase(decodeKind);
            }
        }

        if (!pairLoaded) {
            MNN_ERROR(
                "[MNN_CANN_VM] No compatible OMC bundle matched device '%s' (driver=%s, embeddedBundles=%zu, "
                "resDir='%s')\n",
                chosenName.c_str(), mApi->driverName(), kCannNumSocBundles, configuredResDir.c_str());
            if (mOptions) {
                mOptions->report(
                    MNN_CANN_STAGE_RUNTIME, NO_EXECUTION,
                    "No compatible Kirin AscendC VM .omc matched device (check acceleratorResourceDirectory)");
            }
            return false;
        }
        mVmBuildMs = mVmExecutors[coreKind].buildMs;
        decodeBuildMs = mVmExecutors[decodeKind].buildMs;
    }

    OH_NNExecutor* coreExec = mVmExecutors[coreKind].executor;
    auto createIoTensor = [&](bool isInput, size_t idx, NN_Tensor*& outTensor, void*& outHost) -> bool {
        NN_TensorDesc* desc =
            isInput ? mApi->executorCreateInputDesc(coreExec, idx) : mApi->executorCreateOutputDesc(coreExec, idx);
        if (!desc) {
            MNN_ERROR("[MNN_CANN_VM] CreateTensorDesc failed (%s[%zu])\n", isInput ? "in" : "out", idx);
            return false;
        }
        NN_Tensor* tensor = mApi->tensorCreate(mDeviceId, desc);
        mApi->tensorDescDestroy(&desc);
        if (!tensor) {
            MNN_ERROR("[MNN_CANN_VM] OH_NNTensor_Create failed (%s[%zu])\n", isInput ? "in" : "out", idx);
            return false;
        }
        void* ptr = mApi->tensorGetDataBuffer(tensor);
        if (!ptr) {
            MNN_ERROR("[MNN_CANN_VM] GetDataBuffer returned null (%s[%zu])\n", isInput ? "in" : "out", idx);
            mApi->tensorDestroy(&tensor);
            return false;
        }
        outTensor = tensor;
        outHost = ptr;
        return true;
    };

    // VM Inputs: [0..9] = 10 uniform 144 MiB ION banks (lazy-allocated on demand!), [10] = cmd_buf; Output: [0] =
    // status
    void* pCmd = nullptr;
    void* pStatus = nullptr;
    if (!createIoTensor(true, static_cast<size_t>(kVmBankSlots), mCmdTensor, pCmd) ||
        !createIoTensor(false, 0, mStatusTensor, pStatus)) {
        return false;
    }

    mCmdHost = static_cast<int32_t*>(pCmd);
    mStatusHost = static_cast<uint16_t*>(pStatus);
    std::memset(mCmdHost, 0, kVmCmdElems * sizeof(int32_t));
    std::memset(mStatusHost, 0, 16 * sizeof(uint16_t));

    // Standard MNN EagerBufferAllocators backed by the uniform 144 MiB ION Page Pool (0 MiB pre-allocated!)
    auto staticBankAlloc = std::make_shared<CANNIonBankAllocator>(this, IonPoolKind::Static);
    auto kvBankAlloc = std::make_shared<CANNIonBankAllocator>(this, IonPoolKind::Kv);
    auto dynBankAlloc = std::make_shared<CANNIonBankAllocator>(this, IonPoolKind::Dynamic);
    mStaticAllocator.reset(new EagerBufferAllocator(staticBankAlloc, kVmAlignBytes, kVmUsableBankBytes));
    mKvAllocator.reset(new EagerBufferAllocator(kvBankAlloc, kVmAlignBytes, kVmUsableBankBytes));
    mDynamicParentAllocator.reset(new EagerBufferAllocator(dynBankAlloc, kVmAlignBytes, kVmUsableBankBytes));

    MNN_PRINT(
        "[MNN_CANN_VM] Initialized dual-phase AscendC VMs on %s [driver=%s, soc=%s, embeddedBundles=%zu] "
        "(prefillOmc=%zu B/%.1f ms, decodeOmc=%zu B/%.1f ms, bank=%.0f MiB x %d slots, maxSeq=%d, lazyION=0 MiB)\n",
        chosenName.c_str(), mApi->driverName(), selectedSocLabel.c_str(), kCannNumSocBundles, loadedPrefillBytes,
        mVmBuildMs, loadedDecodeBytes, decodeBuildMs, static_cast<double>(kVmBankBytes) / (1024.0 * 1024.0),
        kVmBankSlots, mMaxKvSeqLen);
    return true;
}

// -----------------------------------------------------------------------------
// Multi-Bank, Multi-VM Command Buffer & Execution
// -----------------------------------------------------------------------------

static std::atomic<uint64_t> gProfOpUs[16] = {};
static std::atomic<uint64_t> gProfOpCnt[16] = {};
static std::atomic<uint64_t> gProfSyncCnt{0};
static std::atomic<uint64_t> gProfTotalUs{0};
std::atomic<uint64_t> gProfCpuGemvUs{0};

int getProfOpsMode() {
    static std::atomic<int> sMode{-1};
    int mode = sMode.load(std::memory_order_acquire);
    if (mode < 0) {
        const char* v = std::getenv("MNN_CANN_PROF_OPS");
        mode = (v != nullptr && (v[0] == '1' || v[0] == '2')) ? (v[0] - '0') : 0;
        sMode.store(mode, std::memory_order_release);
    }
    return mode;
}

static bool isVmOpSupported(uint32_t vmKind, uint32_t op, const int32_t cmd[16]) {
    const uint32_t coreKind = static_cast<uint32_t>(CANNVmKind::CoreLlm);
    const uint32_t moeKind = static_cast<uint32_t>(CANNVmKind::MoELlm);
    const uint32_t decKind = static_cast<uint32_t>(CANNVmKind::DecodeLlm);
    if (op == 0U || op > kVmOpW4A8MatMul || (vmKind != coreKind && vmKind != moeKind && vmKind != decKind)) {
        return false;
    }
    if (op == kVmOpRmsNorm) {
        if (cmd[1] <= 0 || cmd[2] < 128 || cmd[2] > 4096 || (cmd[2] % 128) != 0) {
            return false;
        }
        if (cmd[6] == -2 && (cmd[2] != 128 || vmKind == moeKind)) {
            return false;
        }
        return true;
    }
    if (op == kVmOpW4A16MatMul) {
        if (cmd[1] <= 0 || cmd[2] < 64 || cmd[2] > 16384 || (cmd[2] % 64) != 0 || cmd[3] <= 0 || cmd[3] > 524288) {
            return false;
        }
        const bool fuseSwiGLU = ((cmd[10] & 1) != 0);
        if (fuseSwiGLU) {
            // Fused SwiGLU epilogues transfer outValid = nValid / 2 in 32-byte (16-FP16) DMA blocks on all VMs.
            if ((cmd[3] % 32) != 0) {
                return false;
            }
        } else if ((cmd[3] % 16) != 0) {
            const bool smallUnalignedN = (cmd[3] <= 128 && (cmd[3] % 4) == 0);
            if (!smallUnalignedN || vmKind == coreKind || (vmKind == decKind && cmd[1] != 1)) {
                return false;
            }
        }
        if (vmKind == decKind && (cmd[1] != 1 || cmd[2] > 10240)) {
            return false;
        }
        return true;
    }
    if (op == kVmOpW8A8MatMul) {
        if (vmKind == moeKind || cmd[1] <= 0 || cmd[2] < 128 || cmd[2] > 16384 || (cmd[2] % 128) != 0 || cmd[3] <= 0 ||
            cmd[3] > 32768) {
            return false;
        }
        const bool fuseSwiGLU = ((cmd[10] & 1) != 0);
        if ((cmd[3] % (fuseSwiGLU ? 32 : 16)) != 0) {
            return false;
        }
        if (vmKind == decKind && cmd[1] != 1) {
            return false;
        }
        return true;
    }
    if (op == kVmOpW4A8MatMul) {
        if (vmKind == decKind || cmd[1] <= 1 || cmd[2] < 128 || cmd[2] > 16384 || (cmd[2] % 128) != 0 || cmd[3] <= 0 ||
            cmd[3] > 32768) {
            return false;
        }
        const bool fuseSwiGLU = ((cmd[10] & 1) != 0);
        if ((cmd[3] % (fuseSwiGLU ? 32 : 16)) != 0) {
            return false;
        }
        if ((fuseSwiGLU || vmKind == moeKind) && cmd[2] > 3072) {
            return false;
        }
        return true;
    }
    if (op == kVmOpRoPE) {
        const int S = cmd[1];
        const int nQ = cmd[2];
        const int nKV = cmd[3];
        const int D = cmd[4];
        if (S <= 0 || nQ <= 0 || nKV <= 0 || (D != 64 && D != 128 && D != 256)) {
            return false;
        }
        const int rawRopeDim = static_cast<int>(static_cast<uint32_t>(cmd[11]) & 0xFFFFU);
        const int ropeDim = (rawRopeDim > 0 && rawRopeDim <= D) ? rawRopeDim : D;
        if (ropeDim <= 0 || ropeDim > D || ropeDim > 128 || (ropeDim % 32) != 0) {
            return false;
        }
        const int qDim = nQ * D;
        const int kDim = nKV * D;
        if (qDim > 16384 || kDim > 8192) {
            return false;
        }
        const bool interleaved = ((static_cast<uint32_t>(cmd[11]) >> 16U) & 1U) != 0U;
        if (interleaved && (D != 64 || ropeDim != 64)) {
            return false;
        }
        if (vmKind == coreKind) {
            return !interleaved;
        }
        if (vmKind == decKind) {
            return S == 1 && kDim <= 4096;
        }
        // MoELlm instantiates RoPeHeadsVF<true> (FullRope=true, no unrotated tail copy).
        return D <= 128 && ropeDim == D && cmd[12] <= 0 && qDim <= 8192 && kDim <= 4096;
    }
    if (op == kVmOpGqaFlashAttn) {
        const int S = cmd[1];
        const int pastLen = cmd[2];
        const int maxSeq = cmd[3];
        const int nQ = cmd[4];
        const int nKV = cmd[5];
        const int D = cmd[6];
        if (S <= 0 || pastLen < 0 || maxSeq <= 0 || pastLen + S > maxSeq || nQ <= 0 || nKV <= 0 || (nQ % nKV) != 0 ||
            (D != 64 && D != 128 && D != 256)) {
            return false;
        }
        if (vmKind == decKind) {
            // DecodeLlm holds qHoldUb[0..8191], outUb[8192..16383], kNewUb[4096..16383] in 32 KB UB pools.
            return S == 1 && (nQ * D) <= 8192 && (nKV * D) <= 12288;
        }
        if (vmKind == moeKind) {
            return D <= 128;
        }
        return true;
    }
    if (op >= kVmOpBinaryAdd && op <= kVmOpBinaryMulSilu) {
        return cmd[1] > 0 && (cmd[1] % 16) == 0;
    }
    if (op == kVmOpUnarySilu) {
        return vmKind != moeKind && cmd[1] > 0 && (cmd[1] % 16) == 0;
    }
    if (op == kVmOpLinearAttn) {
        const int S = cmd[1];
        const int Hk = (cmd[2] >> 8) & 0xFF;
        const int Hv = cmd[2] & 0xFF;
        const int dk = (cmd[3] >> 16) & 0xFFFF;
        const int dv = cmd[3] & 0xFFFF;
        return vmKind != moeKind && S > 0 && S <= 512 && Hk > 0 && Hv > 0 && Hv <= 32 && (Hv % Hk) == 0 &&
               (Hv % 16) == 0 && dk == 128 && dv == 128;
    }
    if (op == kVmOpMoeTopKRoute) {
        return vmKind != coreKind && cmd[1] > 0 && cmd[2] > 0 && cmd[2] <= 256 && cmd[3] > 0 && cmd[3] <= 16 &&
               cmd[3] <= cmd[2];
    }
    if (op == kVmOpMoeIndexedLinear) {
        if (vmKind == coreKind || cmd[1] <= 0 || cmd[2] < 64 || cmd[2] > 4096 || (cmd[2] % 64) != 0 || cmd[3] < 128 ||
            cmd[3] > 16384 || (cmd[3] % 128) != 0) {
            return false;
        }
        const uint32_t topK = (static_cast<uint32_t>(cmd[4]) >> 16U) & 0xFFU;
        const uint32_t flg = (static_cast<uint32_t>(cmd[4]) >> 24U) & 0xFFU;
        if (topK == 0U || topK > 16U) {
            return false;
        }
        if (vmKind == decKind) {
            const uint32_t xTotal =
                ((flg & 1U) != 0U) ? (topK * static_cast<uint32_t>(cmd[2])) : static_cast<uint32_t>(cmd[2]);
            if (cmd[1] != 1 || xTotal > 2816U || (((flg & 4U) != 0U) && static_cast<uint32_t>(cmd[3]) > 2048U)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

ErrorCode CANNRuntime::pushCmd(const int* bankIds, int numBanks, const int32_t cmd[16], uint32_t vmKind,
                               const PendingRange* ranges, int numRanges) const {
    std::lock_guard<std::mutex> lock(mExecMutex);
    if (!mValid) {
        return NOT_SUPPORT;
    }
    if (this->pExecutionStatus != NO_ERROR) {
        return static_cast<ErrorCode>(this->pExecutionStatus);
    }
    if (numBanks > 8) {
        MNN_ERROR("[MNN_CANN_VM] pushCmd numBanks=%d > 8\n", numBanks);
        return COMPUTE_SIZE_ERROR;
    }

    const uint32_t coreKind = static_cast<uint32_t>(CANNVmKind::CoreLlm);
    const uint32_t moeKind = static_cast<uint32_t>(CANNVmKind::MoELlm);
    const uint32_t decKind = static_cast<uint32_t>(CANNVmKind::DecodeLlm);
    const bool forcePrefillNpu = (vmKind == static_cast<uint32_t>(CANNVmKind::PrefillCoreLlm));
    if (forcePrefillNpu) {
        vmKind = coreKind;
    }

    const uint32_t op = static_cast<uint32_t>(cmd[0]);
    ErrorCode cpuRc = NO_ERROR;
    if (!forcePrefillNpu && tryExecPagedDecodeOnCpuLocked(bankIds, numBanks, cmd, cpuRc)) {
        return cpuRc;
    }
    if (mInPagedCpuDecodeTail) {
        mInPagedCpuDecodeTail = false;
        setBigPoolActiveLocked(false);
    }
    mCpuXCacheValid = false;
    syncCpuKvMirrorsBeforeNpuCmdLocked(bankIds, numBanks, cmd);
    const uint32_t defVm = mDefaultVmKind.load(std::memory_order_relaxed);

    if (forcePrefillNpu) {
        const bool preferMoe = (defVm == moeKind) && hasVm(moeKind) && isVmOpSupported(moeKind, op, cmd);
        if (preferMoe) {
            vmKind = moeKind;
        } else if (isVmOpSupported(coreKind, op, cmd)) {
            vmKind = coreKind;
        } else if ((hasVm(moeKind) || const_cast<CANNRuntime*>(this)->ensureMoeVm(false)) &&
                   isVmOpSupported(moeKind, op, cmd)) {
            vmKind = moeKind;
        } else {
            vmKind = coreKind;
        }
        mLastPhaseVmKind = vmKind;
    } else if (op >= kVmOpBinaryAdd && op <= kVmOpUnarySilu) {
        // Elementwise ops pass totalElems in cmd[1] (not M/S): stay sticky to the active phase VM!
        uint32_t stickyVm = (mCmdCount > 0) ? mPendingVmKind : mLastPhaseVmKind;
        if (op == kVmOpUnarySilu && stickyVm == moeKind) {
            stickyVm = coreKind;
        }
        vmKind = stickyVm;
    } else if (op == kVmOpRmsNorm && mLastPhaseVmKind == decKind && cmd[1] > 1 && cmd[1] <= 64 && cmd[2] <= 256) {
        // Separate per-head Q/K RMSNorm fallback during S==1 Decode stays in DecodeLlm without a VM switch.
        vmKind = decKind;
    } else if (cmd[1] == 1 && mCmdCount > 0 && mPendingVmKind != decKind && isVmOpSupported(mPendingVmKind, op, cmd) &&
               (op == kVmOpW4A16MatMul || op == kVmOpRmsNorm || op == kVmOpW8A8MatMul)) {
        // Keep Prefill's tail final_norm (M==1) + lm_head (M==1) inside the already-open Prefill RunSync batch
        // ONLY when that active VM natively supports the opcode/mode!
        vmKind = mPendingVmKind;
    } else if (cmd[1] == 1) {
        if (isVmOpSupported(decKind, op, cmd)) {
            vmKind = decKind;
        } else if (op == kVmOpMoeIndexedLinear &&
                   (hasVm(moeKind) || const_cast<CANNRuntime*>(this)->ensureMoeVm(false)) &&
                   isVmOpSupported(moeKind, op, cmd)) {
            vmKind = moeKind;
        } else if (isVmOpSupported(coreKind, op, cmd)) {
            vmKind = coreKind;
        } else if ((hasVm(moeKind) || const_cast<CANNRuntime*>(this)->ensureMoeVm(false)) &&
                   isVmOpSupported(moeKind, op, cmd)) {
            vmKind = moeKind;
        } else {
            vmKind = decKind;
        }
        mLastPhaseVmKind = vmKind;
    } else {
        const bool preferMoe = ((vmKind == moeKind) || (defVm == moeKind)) && hasVm(moeKind);
        if (preferMoe && isVmOpSupported(moeKind, op, cmd)) {
            vmKind = moeKind;
        } else if (isVmOpSupported(coreKind, op, cmd)) {
            vmKind = coreKind;
        } else if ((hasVm(moeKind) || const_cast<CANNRuntime*>(this)->ensureMoeVm(false)) &&
                   isVmOpSupported(moeKind, op, cmd)) {
            vmKind = moeKind;
        } else {
            vmKind = coreKind;
        }
        mLastPhaseVmKind = vmKind;
    }
    if (!isVmOpSupported(vmKind, op, cmd)) {
        MNN_ERROR("[MNN_CANN_VM] Refusing unsupported op=%u (M=%d K=%d N=%d) on vmKind=%u\n", op, cmd[1], cmd[2],
                  cmd[3], vmKind);
        this->pExecutionStatus = NOT_SUPPORT;
        return NOT_SUPPORT;
    }
    // Check if this command references a virtual paged host weight bank.
    int cmdPagedBankId = -1;
    int cmdPagedSlot = 0;
    const int numStageSnap = mNumStagingSlots.load(std::memory_order_acquire);
    if (numStageSnap > 0 && bankIds != nullptr) {
        std::lock_guard<std::mutex> block(mBankMutex);
        const int numStage = mNumStagingSlots.load(std::memory_order_relaxed);
        for (int i = 0; i < numBanks; ++i) {
            const int bid = bankIds[i];
            if (bid >= 0 && static_cast<size_t>(bid) < mAllBanks.size() && mAllBanks[static_cast<size_t>(bid)] &&
                mAllBanks[static_cast<size_t>(bid)]->isPagedHost) {
                if (cmdPagedBankId >= 0 && cmdPagedBankId != bid) {
                    MNN_ERROR("[MNN_CANN_VM] Single VM command cannot bind 2 distinct paged banks (%d, %d)\n",
                              cmdPagedBankId, bid);
                    return COMPUTE_SIZE_ERROR;
                }
                cmdPagedBankId = bid;
                const int ord = mAllBanks[static_cast<size_t>(bid)]->pagedOrderIdx;
                cmdPagedSlot = (numStage > 1 && ord >= 0) ? (ord % numStage) : 0;
            }
        }
    }

    const bool profOps = (getProfOpsMode() == 1);
    uint64_t cmdMacs = 0;
    if (vmKind != decKind) {
        const uint32_t opCode = static_cast<uint32_t>(cmd[0]);
        if ((opCode == kVmOpW4A16MatMul || opCode == kVmOpW8A8MatMul || opCode == kVmOpW4A8MatMul) && cmd[1] > 1 &&
            cmd[2] > 0 && cmd[3] > 0) {
            cmdMacs = static_cast<uint64_t>(cmd[1]) * static_cast<uint64_t>(cmd[2]) * static_cast<uint64_t>(cmd[3]);
        } else if (opCode == kVmOpGqaFlashAttn && cmd[1] > 1 && cmd[2] >= 0 && cmd[4] > 0 && cmd[6] > 0) {
            cmdMacs = 2ULL * static_cast<uint64_t>(cmd[1]) *
                      (static_cast<uint64_t>(cmd[1]) + static_cast<uint64_t>(cmd[2])) * static_cast<uint64_t>(cmd[4]) *
                      static_cast<uint64_t>(cmd[6]);
        }
    }
    // Keep each Prefill RunSync safely below the Kirin NPU ~1000 ms single-execution watchdog (~400-450 ms budget).
    static constexpr uint64_t kMaxPrefillMacsPerRunSync = 1100000000000ULL;
    if (mCmdCount > 0) {
        bool switchPagedBank = false;
        if (cmdPagedBankId >= 0) {
            if (vmKind == decKind && numStageSnap >= 2) {
                // In Decode, P0 (S0) and P1 (S1) occupy disjoint physical staging tensors and can execute together
                // in the same 10-bank RunSync batch! Flush only if the SAME staging slot changes bank.
                switchPagedBank =
                    (mActivePagedSlotBanks[cmdPagedSlot] >= 0 && mActivePagedSlotBanks[cmdPagedSlot] != cmdPagedBankId);
            } else {
                // In Prefill, bind at most 1 staging slot per RunSync so the companion slot stays free for async
                // Ping-Pong prefetching!
                switchPagedBank = (mActivePagedSlotBanks[0] >= 0 && mActivePagedSlotBanks[0] != cmdPagedBankId) ||
                                  (mActivePagedSlotBanks[1] >= 0 && mActivePagedSlotBanks[1] != cmdPagedBankId);
            }
        }
        const bool prefillWatchdogSplit =
            (mPendingPrefillMacs > 0 && cmdMacs > 0 && (mPendingPrefillMacs + cmdMacs) > kMaxPrefillMacsPerRunSync);
        if (mPendingVmKind != vmKind || mCmdCount >= kVmMaxCmdsPerBatch || switchPagedBank || prefillWatchdogSplit) {
            ErrorCode rc = flushLocked();
            if (rc != NO_ERROR)
                return rc;
        } else if (profOps) {
            const int32_t prevOp = mCmdHost[16 + (mCmdCount - 1) * 16];
            if (prevOp != cmd[0]) {
                ErrorCode rc = flushLocked();
                if (rc != NO_ERROR)
                    return rc;
            }
        }
    }

    // Count how many new unique banks this command needs beyond the currently active 10 RunSync slots.
    int newUnique[8];
    int newUniqueCount = 0;
    for (int i = 0; i < numBanks; ++i) {
        const int bid = bankIds ? bankIds[i] : -1;
        if (bid < 0)
            continue;
        bool exists = false;
        for (int s = 0; s < mActiveBankCount; ++s) {
            if (mActiveBanks[s] == bid) {
                exists = true;
                break;
            }
        }
        if (!exists) {
            for (int k = 0; k < newUniqueCount; ++k) {
                if (newUnique[k] == bid) {
                    exists = true;
                    break;
                }
            }
        }
        if (!exists) {
            newUnique[newUniqueCount++] = bid;
        }
    }

    if (mActiveBankCount + newUniqueCount > kVmBankSlots) {
        ErrorCode rc = flushLocked();
        if (rc != NO_ERROR)
            return rc;
    }

    // Map each operand bankId to an active RunSync slot [0..9] and pack 4-bit nibbles into cmd[15].
    uint32_t packedSlots = 0U;
    for (int i = 0; i < numBanks; ++i) {
        const int bid = bankIds ? bankIds[i] : -1;
        int slot = 0;
        if (bid >= 0) {
            int found = -1;
            for (int s = 0; s < mActiveBankCount; ++s) {
                if (mActiveBanks[s] == bid) {
                    found = s;
                    break;
                }
            }
            if (found >= 0) {
                slot = found;
            } else {
                if (mActiveBankCount >= kVmBankSlots) {
                    MNN_ERROR("[MNN_CANN_VM] Command requires > %d distinct ION banks\n", kVmBankSlots);
                    return COMPUTE_SIZE_ERROR;
                }
                slot = mActiveBankCount;
                mActiveBanks[mActiveBankCount++] = bid;
            }
        }
        packedSlots |= (static_cast<uint32_t>(slot & 0xF) << (static_cast<uint32_t>(i) * 4U));
    }

    int32_t* dst = mCmdHost + 16 + mCmdCount * 16;
    std::memcpy(dst, cmd, 15 * sizeof(int32_t));
    dst[15] = static_cast<int32_t>(packedSlots);
    if (cmdPagedBankId >= 0) {
        mActivePagedSlotBanks[cmdPagedSlot] = cmdPagedBankId;
    }
    mPendingVmKind = vmKind;
    mPendingPrefillMacs += cmdMacs;
    ++mCmdCount;
    if (ranges != nullptr && numRanges > 0) {
        for (int i = 0; i < numRanges; ++i) {
            if (ranges[i].bankId >= 0 && ranges[i].end > ranges[i].begin) {
                mPendingRanges.push_back(ranges[i]);
            }
        }
    }
    return NO_ERROR;
}

void CANNRuntime::recordPendingRange(int bankId, uint32_t offset, uint32_t bytes, bool isWrite) const {
    if (bankId < 0 || bytes == 0U) {
        return;
    }
    std::lock_guard<std::mutex> lock(mExecMutex);
    if (mCmdCount <= 0) {
        return;
    }
    mPendingRanges.push_back({bankId, offset, offset + bytes, isWrite});
}

bool CANNRuntime::hasPendingOverlap(int bankId, uint32_t offset, uint32_t bytes, bool writeOnly) const {
    std::lock_guard<std::mutex> lock(mExecMutex);
    if (mCmdCount <= 0) {
        return false;
    }
    if (bankId < 0 || bytes == 0U) {
        return true;
    }
    const uint32_t end = offset + bytes;
    for (const auto& r : mPendingRanges) {
        if (writeOnly && !r.isWrite) {
            continue;
        }
        if (r.bankId == bankId && offset < r.end && r.begin < end) {
            return true;
        }
    }
    return false;
}

ErrorCode CANNRuntime::flush() const {
    std::lock_guard<std::mutex> lock(mExecMutex);
    return flushLocked();
}

int CANNRuntime::pendingCmdCount() const {
    std::lock_guard<std::mutex> lock(mExecMutex);
    return mCmdCount;
}

ErrorCode CANNRuntime::flushLocked() const {
    if (!mValid || mCmdCount == 0) {
        return NO_ERROR;
    }

    setBigPoolActiveLocked(false);

    OH_NNExecutor* executor = nullptr;
    {
        std::lock_guard<std::mutex> vlock(mVmMutex);
        auto it = mVmExecutors.find(mPendingVmKind);
        if (it != mVmExecutors.end()) {
            executor = it->second.executor;
        }
    }
    if (!executor) {
        MNN_ERROR("[MNN_CANN_VM] No registered VM executor for kind=%u\n", mPendingVmKind);
        mCmdCount = 0;
        mPendingPrefillMacs = 0;
        mActiveBankCount = 0;
        mActivePagedSlotBanks[0] = -1;
        mActivePagedSlotBanks[1] = -1;
        mPendingRanges.clear();
        for (int s = 0; s < kVmBankSlots; ++s) {
            mActiveBanks[s] = -1;
        }
        this->pExecutionStatus = NOT_SUPPORT;
        return NOT_SUPPORT;
    }

    struct AsyncPrefetchReq {
        int slot;
        int bankId;
        uint8_t* dst;
        const uint8_t* src;
        size_t len;
    };

    NN_Tensor* bankTensors[kVmBankSlots] = {};
    AsyncPrefetchReq curStages[2] = {};
    int numCurStages = 0;
    bool slotBound[2] = {false, false};
    AsyncPrefetchReq prefetches[2] = {};
    int numPrefetches = 0;

    {
        std::lock_guard<std::mutex> block(mBankMutex);
        auto getPagedCopySpan = [&](int bid, const uint8_t*& srcOut, size_t& lenOut) -> bool {
            if (bid < 0 || static_cast<size_t>(bid) >= mAllBanks.size() || !mAllBanks[static_cast<size_t>(bid)] ||
                !mAllBanks[static_cast<size_t>(bid)]->hostPtr) {
                return false;
            }
            const auto& pb = mAllBanks[static_cast<size_t>(bid)];
            const size_t endOff = std::min(pb->highWaterBytes, kVmBankBytes);
            srcOut = pb->hostPtr + kSharedConstHeaderBytes;
            lenOut = (endOff > kSharedConstHeaderBytes) ? (endOff - kSharedConstHeaderBytes) : 0ULL;
            return true;
        };

        const int numStage = mNumStagingSlots.load(std::memory_order_relaxed);
        auto resetFlushStateOnError = [&]() {
            mCmdCount = 0;
            mPendingPrefillMacs = 0;
            mActiveBankCount = 0;
            mActivePagedSlotBanks[0] = -1;
            mActivePagedSlotBanks[1] = -1;
            mPendingRanges.clear();
            for (int s = 0; s < kVmBankSlots; ++s) {
                mActiveBanks[s] = -1;
            }
            this->pExecutionStatus = COMPUTE_SIZE_ERROR;
        };

        int singleActiveOrderIdx = -1;
        int singleActiveSlot = -1;
        for (int sl = 0; sl < 2; ++sl) {
            const int pBid = mActivePagedSlotBanks[sl];
            if (pBid < 0) {
                continue;
            }
            const uint8_t* cSrc = nullptr;
            size_t cLen = 0;
            if (sl >= numStage || static_cast<size_t>(pBid) >= mAllBanks.size() ||
                !mAllBanks[static_cast<size_t>(pBid)] || !getPagedCopySpan(pBid, cSrc, cLen) || !mStagingBanks[sl] ||
                !mStagingBanks[sl]->tensor || !mStagingBanks[sl]->hostPtr) {
                MNN_ERROR("[MNN_CANN_VM] Invalid paged bank state (slot=%d, pagedId=%d)\n", sl, pBid);
                resetFlushStateOnError();
                return COMPUTE_SIZE_ERROR;
            }
            slotBound[sl] = true;
            curStages[numCurStages++] = {sl, pBid, mStagingBanks[sl]->hostPtr + kSharedConstHeaderBytes, cSrc, cLen};
            const int ord = mAllBanks[static_cast<size_t>(pBid)]->pagedOrderIdx;
            singleActiveOrderIdx = (ord >= 0) ? ord : sl;
            singleActiveSlot = sl;
        }

        auto queuePrefetchByOrder = [&](int orderIdx) {
            if (numStage <= 0 || orderIdx < 0 || static_cast<size_t>(orderIdx) >= mPagedBankOrder.size() ||
                numPrefetches >= 2) {
                return;
            }
            const int slot = (numStage > 1) ? (orderIdx % numStage) : 0;
            if (slotBound[slot]) {
                return; // Never overwrite a slot bound by the active RunSync!
            }
            CANNIonBank* dstStage = mStagingBanks[slot];
            if (!dstStage || !dstStage->tensor || !dstStage->hostPtr) {
                return;
            }
            const int bid = mPagedBankOrder[static_cast<size_t>(orderIdx)];
            const uint8_t* pSrc = nullptr;
            size_t pLen = 0;
            if (!getPagedCopySpan(bid, pSrc, pLen)) {
                return;
            }
            for (int k = 0; k < numPrefetches; ++k) {
                if (prefetches[k].slot == slot) {
                    return;
                }
            }
            prefetches[numPrefetches++] = {slot, bid, dstStage->hostPtr + kSharedConstHeaderBytes, pSrc, pLen};
        };

        const bool isDecodePhase = (mPendingVmKind == static_cast<uint32_t>(CANNVmKind::DecodeLlm));

        if (numCurStages == 1 && numStage >= 2) {
            if (!isDecodePhase) {
                if (static_cast<size_t>(singleActiveOrderIdx + 1) < mPagedBankOrder.size()) {
                    queuePrefetchByOrder(singleActiveOrderIdx + 1);
                } else {
                    queuePrefetchByOrder(1 - singleActiveSlot);
                }
            } else {
                queuePrefetchByOrder(1 - singleActiveSlot);
            }
        } else if (numCurStages == 0 && numStage > 0 && !mPagedBankOrder.empty()) {
            queuePrefetchByOrder(0);
            if (numStage >= 2 && mPagedBankOrder.size() >= 2) {
                queuePrefetchByOrder(1);
            }
        }

        // Select fallbackTensor strictly from non-staging physical banks (or a currently bound staging slot)
        // so an unbound staging slot being asynchronously written is NEVER passed to executorRunSync!
        NN_Tensor* fallbackTensor = nullptr;
        for (int s = 0; s < mActiveBankCount; ++s) {
            const int bid = mActiveBanks[s];
            if (bid >= 0 && static_cast<size_t>(bid) < mAllBanks.size()) {
                const auto& b = mAllBanks[static_cast<size_t>(bid)];
                if (b && !b->isPagedHost && b->tensor) {
                    fallbackTensor = b->tensor;
                    break;
                }
            }
        }
        if (!fallbackTensor && !mStaticPhysBanks.empty() && mStaticPhysBanks[0] && mStaticPhysBanks[0]->tensor) {
            fallbackTensor = mStaticPhysBanks[0]->tensor;
        }
        if (!fallbackTensor) {
            for (int sl = 0; sl < 2; ++sl) {
                if (slotBound[sl] && mStagingBanks[sl] && mStagingBanks[sl]->tensor) {
                    fallbackTensor = mStagingBanks[sl]->tensor;
                    break;
                }
            }
        }
        if (!fallbackTensor) {
            for (const auto& b : mAllBanks) {
                if (!b || !b->tensor) {
                    continue;
                }
                const bool isUnboundStage =
                    ((mStagingBanks[0] == b.get() && !slotBound[0]) || (mStagingBanks[1] == b.get() && !slotBound[1]));
                if (!isUnboundStage) {
                    fallbackTensor = b->tensor;
                    break;
                }
            }
        }
        if (!fallbackTensor) {
            MNN_ERROR("[MNN_CANN_VM] No live ION banks available during flush\n");
            resetFlushStateOnError();
            return COMPUTE_SIZE_ERROR;
        }
        for (int s = 0; s < kVmBankSlots; ++s) {
            if (s < mActiveBankCount && mActiveBanks[s] >= 0) {
                const size_t idx = static_cast<size_t>(mActiveBanks[s]);
                if (idx >= mAllBanks.size() || !mAllBanks[idx]) {
                    MNN_ERROR("[MNN_CANN_VM] Invalid bankId=%d (total=%zu)\n", mActiveBanks[s], mAllBanks.size());
                    resetFlushStateOnError();
                    return COMPUTE_SIZE_ERROR;
                }
                if (mAllBanks[idx]->isPagedHost) {
                    const int ord = mAllBanks[idx]->pagedOrderIdx;
                    const int bindSlot = (numStage > 1 && ord >= 0) ? (ord % numStage) : 0;
                    if (bindSlot < 0 || bindSlot >= numStage || bindSlot >= 2 || !mStagingBanks[bindSlot] ||
                        !mStagingBanks[bindSlot]->tensor) {
                        MNN_ERROR("[MNN_CANN_VM] Unhydrated staging slot=%d for paged bankId=%d\n", bindSlot,
                                  mActiveBanks[s]);
                        resetFlushStateOnError();
                        return COMPUTE_SIZE_ERROR;
                    }
                    bankTensors[s] = mStagingBanks[bindSlot]->tensor;
                } else {
                    if (!mAllBanks[idx]->tensor) {
                        MNN_ERROR("[MNN_CANN_VM] Unhydrated physical bankId=%d\n", mActiveBanks[s]);
                        resetFlushStateOnError();
                        return COMPUTE_SIZE_ERROR;
                    }
                    bankTensors[s] = mAllBanks[idx]->tensor;
                }
            } else {
                bankTensors[s] = fallbackTensor;
            }
        }

        // Launch staging & background prefetch tasks while still holding mBankMutex (canonical mBankMutex ->
        // mStageMutex order) so a concurrent freeStatic() -> releaseIonBank() can never free a paged host buffer
        // before mStageSlots[slot].busy is armed.
        for (int i = 0; i < numCurStages; ++i) {
            startAsyncStage(curStages[i].slot, curStages[i].bankId, curStages[i].dst, curStages[i].src,
                            curStages[i].len);
        }
        for (int p = 0; p < numPrefetches; ++p) {
            startAsyncStage(prefetches[p].slot, prefetches[p].bankId, prefetches[p].dst, prefetches[p].src,
                            prefetches[p].len);
        }
    }

    // Ensure all staging slot(s) bound by this RunSync have finished copying before launching NPU execution:
    for (int i = 0; i < numCurStages; ++i) {
        waitAsyncStage(curStages[i].slot);
    }

    mCmdHost[0] = mCmdCount;
    if (mStatusHost != nullptr) {
        mStatusHost[0] = 0U;
    }
    NN_Tensor* ins[kVmBankSlots + 1] = {};
    for (int s = 0; s < kVmBankSlots; ++s) {
        ins[s] = bankTensors[s];
    }
    ins[kVmBankSlots] = mCmdTensor;
    NN_Tensor* outs[1] = {mStatusTensor};

    const char* warmEnv = std::getenv("MNN_CANN_WARM_BIG");
    const bool forceWarmOn = (warmEnv != nullptr && warmEnv[0] == '1');
    const bool forceWarmOff = (warmEnv != nullptr && warmEnv[0] == '0');
    const bool highPowerMode = (mInfo.user != nullptr && mInfo.user->power == BackendConfig::Power_High);
    const bool allowBigWarm = (!forceWarmOff) && (forceWarmOn || highPowerMode);
    const bool keepBigWarmForDecodeTail = allowBigWarm && (mNumStagingSlots.load(std::memory_order_acquire) > 0) &&
                                          (mPendingVmKind == static_cast<uint32_t>(CANNVmKind::DecodeLlm));
    if (keepBigWarmForDecodeTail) {
        ensureBigDecodePoolLocked();
#if defined(__linux__)
        mBigCallerCpu.store(cannGetCurrentCpu(), std::memory_order_relaxed);
#endif
        mNpuDecodeWarmDeadlineUs.store(nowUs() + 80000ULL, std::memory_order_relaxed);
        mNpuDecodeInFlight.store(true, std::memory_order_release);
        setBigPoolActiveLocked(true);
    }

    struct WarmFlightGuard {
        const CANNRuntime* rt;
        bool active;
        ~WarmFlightGuard() {
            if (active && rt) {
                rt->mNpuDecodeInFlight.store(false, std::memory_order_release);
                rt->mNpuDecodeWarmDeadlineUs.store(0ULL, std::memory_order_relaxed);
            }
        }
    } warmGuard{this, keepBigWarmForDecodeTail};

    const uint64_t t0 = nowUs();
    OH_NN_ReturnCode ret = mApi->executorRunSync(executor, ins, static_cast<size_t>(kVmBankSlots + 1), outs, 1);
    const uint64_t dt = nowUs() - t0;
    warmGuard.active = false;
    if (keepBigWarmForDecodeTail) {
        mNpuDecodeInFlight.store(false, std::memory_order_release);
        mNpuDecodeWarmDeadlineUs.store(0ULL, std::memory_order_relaxed);
        if (ret != OH_NN_SUCCESS || (mStatusHost != nullptr && mStatusHost[0] == 0U)) {
            setBigPoolActiveLocked(false);
        }
    }

    mRunSyncCalls.fetch_add(1, std::memory_order_relaxed);
    mExecutedCmds.fetch_add(static_cast<uint64_t>(mCmdCount), std::memory_order_relaxed);
    mRunSyncUs.fetch_add(dt, std::memory_order_relaxed);
    if (getProfOpsMode() > 0) {
        const uint32_t op0 = static_cast<uint32_t>(mCmdHost[16]);
        if (op0 < 16U) {
            gProfOpUs[op0].fetch_add(dt, std::memory_order_relaxed);
            gProfOpCnt[op0].fetch_add(static_cast<uint64_t>(mCmdCount), std::memory_order_relaxed);
        }
        gProfSyncCnt.fetch_add(1, std::memory_order_relaxed);
        gProfTotalUs.fetch_add(dt, std::memory_order_relaxed);
    }

    const int submitted = mCmdCount;
    const int usedBanks = mActiveBankCount;
    mCmdCount = 0;
    mPendingPrefillMacs = 0;
    mActiveBankCount = 0;
    mActivePagedSlotBanks[0] = -1;
    mActivePagedSlotBanks[1] = -1;
    mCpuXCacheValid = false;
    mPendingRanges.clear();
    for (int s = 0; s < kVmBankSlots; ++s) {
        mActiveBanks[s] = -1;
    }

    if (ret != OH_NN_SUCCESS || (mStatusHost != nullptr && mStatusHost[0] == 0U)) {
        MNN_ERROR("[MNN_CANN_VM] OH_NNExecutor_RunSync failed (ret=%d, status=0x%04x, cmds=%d, banks=%d)\n",
                  static_cast<int>(ret), mStatusHost ? static_cast<unsigned>(mStatusHost[0]) : 0U, submitted,
                  usedBanks);
        this->pExecutionStatus = COMPUTE_SIZE_ERROR;
        return COMPUTE_SIZE_ERROR;
    }
    return NO_ERROR;
}

Backend* CANNRuntime::onCreate(const BackendConfig* config, Backend* origin) const {
    (void)origin;
    if (!mValid) {
        return nullptr;
    }
    return new CANNExecutionBackend(this, config);
}

void CANNRuntime::onGabageCollect(int level) {
    flush();
    {
        std::lock_guard<std::mutex> lock(mDynAllocMutex);
        if (mDynamicParentAllocator) {
            mDynamicParentAllocator->release(false);
        }
    }
    {
        std::lock_guard<std::mutex> lock(mStaticAllocMutex);
        if (mStaticAllocator) {
            mStaticAllocator->release(false);
        }
    }
    if (level >= 100) {
        std::lock_guard<std::mutex> lock(mBankMutex);
        purgeFreeIonBanksLocked();
    }
}

float CANNRuntime::onGetMemoryInMB() {
    return getMemoryInMB();
}

float CANNRuntime::getMemoryInMB() const {
    std::lock_guard<std::mutex> lock(mBankMutex);
    size_t liveBanks = 0;
    for (const auto& b : mAllBanks) {
        if (b && b->tensor) {
            ++liveBanks;
        }
    }
    return static_cast<float>(static_cast<double>(liveBanks * kVmBankBytes) / (1024.0 * 1024.0));
}

void CANNRuntime::logSummary(const char* tag) const {
    size_t liveBanks = 0;
    size_t freeBanks = 0;
    size_t sharedHdrBytes = 0;
    {
        std::lock_guard<std::mutex> lock(mBankMutex);
        for (const auto& b : mAllBanks) {
            if (b && b->tensor)
                ++liveBanks;
        }
        freeBanks = mFreeBanks.size();
        sharedHdrBytes = mSharedConstUsed;
    }
    size_t staticTotal = 0;
    {
        std::lock_guard<std::mutex> lock(mStaticAllocMutex);
        if (mStaticAllocator)
            staticTotal += mStaticAllocator->totalSize();
        staticTotal += mOverflowStaticBytes;
    }
    size_t dynTotal = 0;
    {
        std::lock_guard<std::mutex> lock(mDynAllocMutex);
        if (mDynamicParentAllocator)
            dynTotal = mDynamicParentAllocator->totalSize();
    }
    const double totalIonMiB = static_cast<double>(liveBanks * kVmBankBytes) / (1024.0 * 1024.0);
    const uint64_t calls = mRunSyncCalls.load(std::memory_order_relaxed);
    const uint64_t cmds = mExecutedCmds.load(std::memory_order_relaxed);
    const uint64_t us = mRunSyncUs.load(std::memory_order_relaxed);
    if (mProfileEnabled) {
        MNN_ERROR(
            "[MNN_CANN_VM %s] ION=%.1f MiB (liveBanks=%zu freeCached=%zu | staticPool=%.1f MiB dynPool=%.1f MiB "
            "sharedHdr=%.1f KiB) | RunSync=%llu cmds=%llu avgCmds=%.1f totalMs=%.2f\n",
            tag ? tag : "", totalIonMiB, liveBanks, freeBanks, static_cast<double>(staticTotal) / (1024.0 * 1024.0),
            static_cast<double>(dynTotal) / (1024.0 * 1024.0), static_cast<double>(sharedHdrBytes) / 1024.0,
            static_cast<unsigned long long>(calls), static_cast<unsigned long long>(cmds),
            calls > 0 ? static_cast<double>(cmds) / static_cast<double>(calls) : 0.0, static_cast<double>(us) / 1000.0);
    } else {
        MNN_PRINT(
            "[MNN_CANN_VM %s] ION=%.1f MiB (liveBanks=%zu freeCached=%zu | staticPool=%.1f MiB dynPool=%.1f MiB "
            "sharedHdr=%.1f KiB) | RunSync=%llu cmds=%llu avgCmds=%.1f totalMs=%.2f\n",
            tag ? tag : "", totalIonMiB, liveBanks, freeBanks, static_cast<double>(staticTotal) / (1024.0 * 1024.0),
            static_cast<double>(dynTotal) / (1024.0 * 1024.0), static_cast<double>(sharedHdrBytes) / 1024.0,
            static_cast<unsigned long long>(calls), static_cast<unsigned long long>(cmds),
            calls > 0 ? static_cast<double>(cmds) / static_cast<double>(calls) : 0.0, static_cast<double>(us) / 1000.0);
    }
}

void CANNRuntime::onSessionExecuteEnd() const {
    {
        std::lock_guard<std::mutex> lock(mExecMutex);
        mCpuXCacheValid = false;
        setBigPoolActiveLocked(false);
    }
    const uint64_t step = mSessionSteps.fetch_add(1, std::memory_order_relaxed) + 1;
    if (getProfOpsMode() > 0 &&
        (gProfSyncCnt.load(std::memory_order_relaxed) > 0 || gProfCpuGemvUs.load(std::memory_order_relaxed) > 0)) {
        char buf[768];
        std::snprintf(buf, sizeof(buf),
                      "[CANN_OP_PROF step=%llu] totalNpu=%.2fms (syncs=%llu) cpuGemv=%.2fms | "
                      "OP1_RMS=%.2fms(%llu) OP2_W4=%.2fms(%llu) OP12_W8=%.2fms(%llu) OP13_W4A8=%.2fms(%llu) "
                      "OP3_RoPE=%.2fms(%llu) OP4_Attn=%.2fms(%llu) OP9_LinAttn=%.2fms(%llu) OP5_Add=%.2fms(%llu) "
                      "OP6_Mul=%.2fms(%llu) OP7_MulSilu=%.2fms(%llu) OP10_Route=%.2fms(%llu) OP11_MoE=%.2fms(%llu)\n",
                      static_cast<unsigned long long>(step), gProfTotalUs.exchange(0) / 1000.0,
                      static_cast<unsigned long long>(gProfSyncCnt.exchange(0)), gProfCpuGemvUs.exchange(0) / 1000.0,
                      gProfOpUs[1].exchange(0) / 1000.0, static_cast<unsigned long long>(gProfOpCnt[1].exchange(0)),
                      gProfOpUs[2].exchange(0) / 1000.0, static_cast<unsigned long long>(gProfOpCnt[2].exchange(0)),
                      gProfOpUs[12].exchange(0) / 1000.0, static_cast<unsigned long long>(gProfOpCnt[12].exchange(0)),
                      gProfOpUs[13].exchange(0) / 1000.0, static_cast<unsigned long long>(gProfOpCnt[13].exchange(0)),
                      gProfOpUs[3].exchange(0) / 1000.0, static_cast<unsigned long long>(gProfOpCnt[3].exchange(0)),
                      gProfOpUs[4].exchange(0) / 1000.0, static_cast<unsigned long long>(gProfOpCnt[4].exchange(0)),
                      gProfOpUs[9].exchange(0) / 1000.0, static_cast<unsigned long long>(gProfOpCnt[9].exchange(0)),
                      gProfOpUs[5].exchange(0) / 1000.0, static_cast<unsigned long long>(gProfOpCnt[5].exchange(0)),
                      gProfOpUs[6].exchange(0) / 1000.0, static_cast<unsigned long long>(gProfOpCnt[6].exchange(0)),
                      gProfOpUs[7].exchange(0) / 1000.0, static_cast<unsigned long long>(gProfOpCnt[7].exchange(0)),
                      gProfOpUs[10].exchange(0) / 1000.0, static_cast<unsigned long long>(gProfOpCnt[10].exchange(0)),
                      gProfOpUs[11].exchange(0) / 1000.0, static_cast<unsigned long long>(gProfOpCnt[11].exchange(0)));
        MNN_ERROR("%s", buf);
    }
    if (step == 1 || (mProfileEnabled && (step <= 5 || (step % 32) == 0))) {
        char tag[32];
        std::snprintf(tag, sizeof(tag), "Step%llu", static_cast<unsigned long long>(step));
        logSummary(tag);
    }
}

void CANNRuntime::notifyResizeReady() const {
    if (mOptions) {
        mOptions->ready();
    }
}

// -----------------------------------------------------------------------------
// RuntimeCreator registration (lazy — zero dlopen / NPU compilation at registration time)
// -----------------------------------------------------------------------------

class CANNRuntimeCreator : public RuntimeCreator {
public:
    virtual Runtime* onCreate(const Backend::Info& info) const override {
        auto* rt = new CANNRuntime(info);
        if (!rt->isValid()) {
            delete rt;
            return nullptr;
        }
        return rt;
    }
    virtual bool onValid(Backend::Info& info) const override { return info.type == MNN_FORWARD_CANN; }
};

MNN_PUBLIC bool registerCANNRuntimeCreator(bool explicitPlugin) {
    (void)explicitPlugin;
    static std::mutex sRegMutex;
    static bool sRegistered = false;
    std::lock_guard<std::mutex> lock(sRegMutex);
    if (sRegistered) {
        return true;
    }
    sRegistered = MNNInsertExtraRuntimeCreator(MNN_FORWARD_CANN, new CANNRuntimeCreator(), false);
    return sRegistered;
}

MNN_PUBLIC void registerCANNBackend() {
    (void)registerCANNRuntimeCreator(false);
}

} // namespace CANN
} // namespace MNN
