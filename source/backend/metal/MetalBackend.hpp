//
//  MetalBackend.hpp
//  MNN
//
//  Created by MNN on 2019/01/30.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MetalBackend_hpp
#define MetalBackend_hpp

#include "core/Backend.hpp"
#include "core/BufferAllocator.hpp"
#include "core/TensorUtils.hpp"
#ifdef MNN_EXPERT_STREAMING
#include "core/OffloadWeights.hpp"
#include "core/IndexedLinearCommon.hpp"
#include "core/ModuleContext.hpp"
#include "core/ExpertOffload.hpp"
#endif
#include <atomic>
#include <mutex>
#include "MNN_generated.h"
#include "MetalDefine.h"
#include "MetalEnv.hpp"
#include <MNN/ErrorCode.hpp>
#include <vector>
#include <queue>
#include <set>
#include <unordered_map>
//#include "MNNMetalContext.h"
#include "MetalCache_generated.h"
using namespace MetalCache;

namespace MNN {
// Flush the per-op GPU profile table (and the timeline CSV when
// MNN_METAL_OP_PROFILE_TIMELINE is set) without waiting for process exit.
// A no-op unless built with -DMNN_METAL_OP_PROFILE=ON; also defined when
// MNN_METAL_ENABLED is off, so callers need no build-flag guard.
void MetalOpProfileFlush();
}

#if MNN_METAL_ENABLED
namespace MNN {

// Native E4M3 pack/unpack and tensor operands require Metal Shading Language 4.1.
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && \
    ((defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000) || \
     (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 270000))
#define MNN_METAL_FP8_SDK_AVAILABLE 1
#endif

inline void setFp8LanguageVersion(MTLCompileOptions *options) {
#ifdef MNN_METAL_FP8_SDK_AVAILABLE
    if (@available(macOS 27.0, iOS 27.0, *)) {
        options.languageVersion = MTLLanguageVersion4_1;
    }
#endif
}

class MetalConvolution1x1; // forward declaration for Gate/Up fusion
class MetalRaster;         // forward declaration for the gated-norm fold leader
class AttentionBufExecution;

// Compile with -DMNN_SESSION_CPU_TRACE: cumulative CPU-side timers for the op encode path
// and command-buffer waits, printed at process exit. Quantifies the
// encode-reuse / ICB leverage ceiling. Not compiled in production builds.
#ifdef MNN_SESSION_CPU_TRACE
struct MetalCpuTrace {
    // Pure onEncode / encoder_for_net (mid-execution flush split off below).
    std::atomic<uint64_t> encodeNs{0};
    std::atomic<uint64_t> encodeOps{0};
    // flushEncoder + commit_net inside a Execution (isCmdBufferCommit path).
    std::atomic<uint64_t> commitNs{0};
    std::atomic<uint64_t> commitCalls{0};
    // Blocking waits on the last-committed command buffer.
    std::atomic<uint64_t> waitNs{0};
    std::atomic<uint64_t> waitCalls{0};
    // per-site wait attribution: 0=resizeFence 1=d2h 2=h2d 3=onSync 4=streaming waves
    std::atomic<uint64_t> waitSiteNs[5]{};
    std::atomic<uint64_t> waitSiteCalls[5]{};
    // GPU-side utilization: per-command-buffer busy time and inter-buffer gaps
    std::atomic<uint64_t> gpuBusyNs{0};
    std::atomic<uint64_t> gpuGapNs{0};
    std::atomic<uint64_t> gpuBuffers{0};
    std::atomic<double> gpuPrevEnd{0.0};
    ~MetalCpuTrace();
};
MetalCpuTrace& metalCpuTrace();
#endif // MNN_SESSION_CPU_TRACE

/** MetalRuntime */
enum MetalTuneLevel {Never = 0, Heavy = 1, Wide = 2, Normal = 3, Fast = 4};

struct TunedInfo;

// Layer 2 of the runtime device model: hardware identity. Fixed per chip,
// unlike the layer-1 family queries, which also depend on the OS.
struct MetalGpuInfo {
    // Die tier (trailing letter of architecture.name), ordered by DRAM
    // bandwidth class; route policy relies on this ordering with >= compares.
    // Suffix evidence (public device reports): Mac base 'g' (M2 g14g, M4 g16g, M5 g17g),
    // Mac Pro/Max 's' (M1 Pro g13s, M5 Pro/Max g17s), Ultra 'd' (g18d), iPhone 'p'
    // (16 Pro g17p, 17 Pro / Air g18p). TierPhone is retired: 'p' reports TierBase so an
    // iPhone routes like the same-generation M base; 's' phones were never observed.
    // One 'p' generation also covers that family's non-Pro chip (g18p = A19 and A19 Pro),
    // so the suffix cannot separate phone models either - generation alone decides.
    // The numeric slot stays reserved so historic `[gpuInfo] tier=` values keep their
    // meaning (2 = Base, 3 = Pro).
    enum Tier { TierUnknown = 0, TierBase = 2, TierPro = 3, TierMax = 4, TierUltra = 5 };
    int gen = 0;              // 0 = unknown
    Tier tier = TierUnknown;
};

class MetalRuntime : public Runtime {
public:
    friend class MetalBackend;
    virtual ~ MetalRuntime();

    void *context() const {
        return mContext;
    }
    // Device facts resolved once at init in three layers (see MetalRuntime
    // ctor): (1) software capability, (2) hardware identity (MetalGpuInfo),
    // (3) cross-op route policy. Per-op thresholds derive from gpuInfo().

    // ---- Layer 1: software capability ----
    bool supportSimdGroupReduce() const {
        return mSimdGroupReduce;
    }
    bool supportSimdGroupMatrix() const {
        return mSimdGroupMatrix;
    }
    // MTLGPUFamilyApple11 = M6/A20 Pro and later.
    bool supportFp8Compute() const {
#ifdef MNN_METAL_FP8_SDK_AVAILABLE
        return mSupportNativeFp8;
#else
        return false;
#endif
    }

#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    // Raw E4M3 weights only require device support. Optional conversion also needs the compute preference.
    bool prefersFp8Compute() const {
        return supportFp8Compute() && hint().floatComputeFormat == FloatFormat::FP8_E4M3;
    }
#endif

    // ---- Layer 2: hardware identity ----
    // Chip tiers key on layer 2 alone; layer-1 capabilities are checked at
    // their own call site.
    const MetalGpuInfo& gpuInfo() const {
        return mGpuInfo;
    }

    // Build/device policy permits Tensor API; kernels still need a valid pipeline.
    bool isSupportTensorApi() const {
        return mSupportTensorApi;
    }
    void setGpuMode(const int cl_mode_num);
    void setCommandQueue(id<MTLCommandQueue> queue, bool userSync);
    id<MTLCommandQueue> getCommandQueue() const {
        return mQueue;
    }
    bool userSync() const {
        return mUserSync;
    }

    std::pair<const void*, size_t> makeCache(TunedInfo* info);
    bool setCache(std::pair<const void*, size_t> cache);
    id<MTLComputePipelineState> findPipeline(const std::vector<std::string>& keys) const;
    // A nil pipeline is remembered as a compile failure rather than dropped, so
    // callers can skip retrying a shader that cannot build. Without this a
    // failing optional fusion re-compiles from source on every resize.
    void insertPipeline(const std::vector<std::string>& keys, id<MTLComputePipelineState> pipeline) const;
    bool pipelineCompileFailed(const std::vector<std::string>& keys) const;
#if MNN_METAL_OP_PROFILE
    // Cache keys a pipeline was compiled with, or nullptr for non-cached pipelines.
    const std::vector<std::string>* pipelineKeys(id<MTLComputePipelineState> pipeline) const;
    // Sorted "K=V;..." macros, or nullptr. Several macro sets can share one key list.
    const std::string* pipelineMacros(id<MTLComputePipelineState> pipeline) const;
    void recordPipelineMacros(id<MTLComputePipelineState> pipeline, MTLCompileOptions* options) const;
#endif
    MetalTuneLevel getTuneLevel() {
        return mTuneLevel;
    }
    std::map<std::pair<std::string, std::vector<uint32_t>>, std::tuple<std::vector<uint32_t>, std::vector<uint32_t>,  uint32_t>>& getTunedThreadGroup() {
        return mTunedThreadGroup;
    };
    std::map<std::string, std::vector<std::pair<std::vector<uint32_t>, std::tuple<std::vector<uint32_t>, std::vector<uint32_t>, uint32_t>>>>& getTunedThreadGroupVec() {
        return mTunedThreadGroupVec;
    }
    virtual Backend *onCreate(const BackendConfig* config, Backend* origin) const override;
    virtual void onGabageCollect(int level) override;
    virtual CompilerType onGetCompilerType() const override {
        return Compiler_Loop;
    }
    virtual int onGetRuntimeStatus(RuntimeStatus statusEnum) const override;
    virtual float onGetMemoryInMB() override;

    virtual std::pair<const void*, size_t> onGetCache() override;
    virtual bool onSetCache(const void* buffer, size_t size) override;

    static MetalRuntime* create(const Backend::Info& info);
    virtual void onMaskOpReady(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                               const MNN::Op* op) override;
    virtual bool onMeasure(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                        const MNN::Op* op, Runtime::OpInfo& dstInfo) const override;
#ifdef MNN_EXPERT_STREAMING
    virtual ErrorCode onGetExpertWeightLayout(const BackendConfig& config, ExpertWeightLayout& layout) const override;
#endif
    SingleBufferWithAllocator* buffer(int index) const {
        return &mDynamic[index];
    }
    BufferAllocator* createDynamicAllocator(int index, bool secondResize) const;

    size_t maxThreadSize() const {
        return mMaxThreadSize;
    }

    void markResourceAllocFailed() const {
        mCommandBufferFailed = true;
    }

    bool runFailed() const {
        return mCommandBufferFailed;
    }

private:
    MetalRuntime(void* context);
    void* mContext = nullptr;
    mutable std::shared_ptr<EagerBufferAllocator> mStaticAllocator;
    mutable std::shared_ptr<EagerBufferAllocator> mStaticAllocatorRaw;
    mutable std::shared_ptr<EagerBufferAllocator> mStaticAllocatorMMap;

    mutable std::vector<SingleBufferWithAllocator> mDynamic;
    MetalTuneLevel mTuneLevel = Wide;
    std::map<std::pair<std::string, std::vector<uint32_t>>, std::tuple<std::vector<uint32_t>, std::vector<uint32_t>, uint32_t>> mTunedThreadGroup;
    std::map<std::string, std::vector<std::pair<std::vector<uint32_t>, std::tuple<std::vector<uint32_t>, std::vector<uint32_t>, uint32_t>>>> mTunedThreadGroupVec;

private:
    id<MTLCommandQueue> mQueue = nil;
    bool mUserSync = false;
    std::vector<uint8_t> mBuffer;
    const void* mCacheOutside = nullptr;
    size_t mCacheOutsideSize = 0;
    TunedInfo* mTunedInfo;
    BackendConfig mDefaultConfig;
    mutable std::map<std::vector<std::string>, id<MTLComputePipelineState>> mCachePipeine;
    mutable std::set<std::vector<std::string>> mFailedPipeline;
#if MNN_METAL_OP_PROFILE
    mutable std::map<id<MTLComputePipelineState>, std::vector<std::string>> mPipelineKeys;
    mutable std::map<id<MTLComputePipelineState>, std::string> mPipelineMacros;
#endif
private:
    // Layer 1: software capability.
    bool mSimdGroupReduce = false;
    bool mSimdGroupMatrix = false;
    bool mMetal4TensorApi = false;
#ifdef MNN_METAL_FP8_SDK_AVAILABLE
    bool mSupportNativeFp8 = false;
#endif
    // Layer 2: hardware identity.
    MetalGpuInfo mGpuInfo;
    // Final capabilities shared by all backends of this runtime.
    bool mSupportTensorApi = false;
    size_t mMaxThreadSize;
    // Sticky session failure (e.g. iOS discarded the buffer under memory
    // pressure). Never auto-reset: later device->host reads would return
    // garbage otherwise. onSync gates on it.
    mutable std::atomic<bool> mCommandBufferFailed{false};
    mutable std::mutex mWaitingMutex;
    mutable id<MTLCommandBuffer> _waiting = nil;
};


class MetalRuntimeAllocator : public BufferAllocator::Allocator {
public:
    class MetalBufferAlloc {
    public:
        MetalBufferAlloc(id<MTLBuffer> buffer) {
            mBuffer = buffer;
        }
        id<MTLBuffer> getBuffer() {
            return mBuffer;
        }
        ~MetalBufferAlloc(){};
    private:
        id<MTLBuffer> mBuffer;
    };

    MetalRuntimeAllocator(id<MTLDevice> device): mDevice(device) {
        // Do nothing
    }
    virtual ~ MetalRuntimeAllocator() = default;
    virtual MemChunk onAlloc(size_t size, size_t align) override;
    virtual void onRelease(MemChunk ptr) override;

private:
    id<MTLDevice> mDevice;
};

/** Metal backend */
class MetalBackend : public Backend {
public:
    /** Metal execution creator */
    class Creator {
    public:
        /**
         * @brief create execution for given input, op on metal backend.
         * @param inputs    given input tensors.
         * @param op        given op.
         * @param backend   metal backend.
         * @return created execution if supported, NULL otherwise.
         */
        virtual Execution *onCreate(const std::vector<Tensor *> &inputs, const MNN::Op *op, Backend *backend, const std::vector<Tensor *> &outputs) const = 0;
    };
    /**
     * @brief register creator for given op type.
     * @param type      given op type.
     * @param creator   registering creator.
     */
    static void addCreator(OpType type, Creator *creator);
    static void setTensor(const MNN::Tensor* tensor, id<MTLComputeCommandEncoder> encoder, int index);
    static void setTensor(const MNN::Tensor* tensor, id<MTLComputeCommandEncoder> encoder, int index,
                          size_t byteOffset);
    static void setMem(const MemChunk& chunk, id<MTLComputeCommandEncoder> encoder, int index);
    static uint8_t* getMemPtr(const MemChunk& chunk);
    static void setBuffer(id<MTLBuffer> buffer, int offset, id<MTLComputeCommandEncoder> encoder, int index);
    static std::pair<id<MTLBuffer>, int> getBuffer(const MNN::Tensor* tensor);
    size_t getTensorSizeInBytes(const Tensor* tensor) const;
    bool reusingStaticWeights() const;
    bool isStaticWeightCached() const;
    bool buildingStaticWeights() const;
#ifdef MNN_EXPERT_STREAMING
    struct MetalRoutePrefetchHub& routePrefetchHub();
    class MetalExpertExecutor& expertExecutor();
    WeightStreamingResource* onCreateWeightStreamingResource() override;
    struct WeightCheckpoint {
        uint32_t slot, layoutSlot;
        size_t bindings, layouts, ranges, chunks;
    };
    WeightCheckpoint weightCheckpoint() const;
    void rollbackWeightCheckpoint(const WeightCheckpoint& checkpoint);
    void setWeightTied(bool tied);
    bool hasNextTiedBinding() const;
    bool finishStaticWeightCopy(id<MTLCommandBuffer> buffer) const;
    const OffloadWeights::QuantLayout* weightLayout() const;
    bool recordWeightLayout(const Op* op, uint32_t ic, uint32_t bits, uint32_t alpha, bool asymmetric);
    void failStaticWeights(ErrorCode code, const char* stage) const;
#endif
    virtual bool onSelectDynamicAllocator(int index, int maxIndex) override;
    id<MTLBuffer> getHostBuffer(size_t size) const;
    // queued host->device upload staging ring (see onCopyBuffer h2d path)
    id<MTLBuffer> acquireUploadStaging(size_t size) const;
    void markUploadStagingUse(id<MTLBuffer> staging, id<MTLCommandBuffer> cmd) const;
    id<MTLBuffer> getConstBuffer(size_t size) const;
    void returnConstBuffer(id<MTLBuffer> buffer) const;
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    id<MTLComputePipelineState> sparseCacheUtilityPipeline(const char* name, bool integerMask) const;
#endif
    id<MTLComputePipelineState> makeComputePipelineWithSourceOption(const char* csource, const char* cname,
                                                                    MTLCompileOptions* options,
                                                                    bool optional = false) const;

public:
    MetalBackend(const MetalRuntime* runtime, bool usefp16AsFp32, BackendConfig::MemoryMode mode);
    virtual ~MetalBackend();
    virtual Runtime* getRuntime() override {
        return (Runtime*)mRuntime;
    }
    const MetalRuntime* runtime() const {
        return mRuntime;
    }
    bool isCachedStaticBuffer(const Tensor* tensor) const;
    
    virtual Backend::MemObj* onAcquire(const Tensor *Tensor, StorageType storageType) override;
    bool onCanShareBuffer(const Tensor* source, const Tensor* view) const override;
    virtual bool onClearBuffer() override;
    virtual void onCopyBuffer(const Tensor *srcTensor, const Tensor *dstTensor) const override;

    virtual Execution *onCreate(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs,
                                const MNN::Op *op) override;

    virtual void onResizeBegin() override;
    virtual ErrorCode onResizeEnd() override;
    virtual void onExecuteBegin() const override;
    virtual void onExecuteEnd() const override;
    virtual int onSync(Tensor::MapType mtype, bool toCpu, const Tensor* dstTensor) override;
    virtual bool onGetTensorInfo(const Tensor* tensor, void* dstInfo) override;

public:
    /**
     * @brief get metal context object
     * @return metal context object pointer
     */
    void *context() const;

    /**
     * @brief copy buffer content to dest tensor
     * @param srcTensor source tensor
     * @param dstTensor destined tensor
     * @param encoder command encoder
     */
    void onCopyBuffer(const Tensor *srcTensor, const Tensor *dstTensor,
                              id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> shape) const;

    void flushEncoder() const;
    id<MTLComputeCommandEncoder> encoder_for_net() const;
#ifdef MNN_EXPERT_STREAMING
    id<MTLComputeCommandEncoder> encoder_concurrent_net() const;
#endif
    
    BufferAllocator* getBufferPool() const;
    EagerBufferAllocator *getStaticBufferPool() const {
        return mRuntime->mStaticAllocator.get();
    }
    id<MTLCommandBuffer> getCommandBufferForBufferCopy() const;
    // commit() joins these handlers before their source state can be reused.
    void addCompletedHandler(MTLCommandBufferHandler handler) const;

    bool isCmdBufferCommit();
#if MNN_METAL_OP_PROFILE
    // Register an execution's op name for per-op GPU profiling (called at onCreate).
    void profileRegisterOp(const Execution* exe, const std::string& name) const;
    // Mark the currently executing op so the next committed command buffer is attributed to it.
    void profileMarkOp(const Execution* exe) const;
    // Append a kernel-variant subtag to the current op profile name. Called from onEncode
    // after the pipeline has been selected so profile rows can distinguish kernels.
    // Example: OpType="Convolution", subtag="gemm_32x64_split_k" -> "Convolution/gemm_32x64_split_k"
    void setProfileSubtag(const std::string& subtag) const;
    // Split an op into sub-passes for profiling. Counter mode: ends the current
    // encoder (cheap, stays in the same command buffer). Legacy mode: commits a
    // command buffer per sub-pass. Returns a fresh encoder tagged with `subtag`.
    id<MTLComputeCommandEncoder> profileNextSubpass(const std::string& subtag) const;
    // Per-op encoder boundary (called by MetalExecution after onEncode in counter mode).
    void profileOpEncoded() const;
    // Called by ops that encode NOTHING (fused followers' early return): an empty
    // encoder's stage-boundary timestamps measure scheduling gaps, not GPU work,
    // so drop its sample instead of polluting the profile.
    void profileDropCurrentSample() const {
        mProfileCurSampleIndex = -1;
    }
    bool profileUseCounters() const {
        return mProfileCounterMode;
    }
#endif
    bool isIphone(){
        return mIsIphone;
    }

    void commit() const;
    void commit_net() const;
    void wait(int traceSite = -1, bool ownOnly = false) const;
    // wait only for this backend's own in-flight command buffer (see member note)
    void waitOwnInflight() const;
#ifdef MNN_EXPERT_STREAMING
    // Append route readback only to an open producer, without creating a new command.
    id<MTLCommandBuffer> pendingCommand() const { return _commandBuffer; }
    // Commits everything encoded on the net so far and hands back that exact command buffer. wait() only
    // joins the runtime's latest commit, which another session of the device may have replaced meanwhile.
    bool commitEncoded(__strong id<MTLCommandBuffer>& command, bool decodeHandoff = false) const;
    // Joins one command buffer this backend committed; false when it ended with an error.
    bool waitCommandBuffer(id<MTLCommandBuffer> buffer) const;
#endif
    id<MTLCommandQueue> queue() const {
        return _commandQueue;
    }
    bool useFp16InsteadFp32() const {
        return mUseFloatAsFp16;
    }
    struct CopyPipeline {
        id<MTLComputePipelineState> pipeline;
        id<MTLBuffer> shape;
        MTLSize localSize;
        MTLSize groupSize;
    };
    BackendConfig::MemoryMode getMemoryMode() const {
        return mMemoryMode;
    }
    bool isSupportTensorApi() const {
        return mRuntime->isSupportTensorApi();
    }
    // Export-time FusedLinear ops finalize their Decode plans after the
    // allocator's compute(), when the planned buffer ranges are known.
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    struct RopeKey;
#endif
    class FusedProjFusionHost {
    public:
        virtual ~FusedProjFusionHost() = default;
        virtual void setupFusion() = 0;
#if defined(MNN_LOW_MEMORY) && defined(MNN_SUPPORT_TRANSFORMER_FUSE)
        virtual void tryValueCache(const Tensor*, const std::shared_ptr<RopeKey>&) {}
#endif
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
        virtual bool tryFp8Output(const Tensor*, int, int) { return false; }
#endif
    };
    void registerFusedProj(FusedProjFusionHost* host) {
        mFusedProjs.push_back(host);
    }
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    bool tryFp8ProjectionInput(const Tensor* input, int area, int channels) {
        return !mFusedProjs.empty() && mFusedProjs.back()->tryFp8Output(input, area, channels);
    }
#endif
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    // After resize only the matching Attention owns the link. RoPE never retains a cache tensor.
    struct RopeKey {
        const Tensor* query;
        const Tensor* key;
        const Tensor* queryInput;
        const Tensor* keyInput;
        AttentionBufExecution* consumer = nullptr;
        bool rowInputs = false;
    };
    std::weak_ptr<RopeKey> offerRopeKey(const Tensor* query, const Tensor* key,
                                        const Tensor* queryInput, const Tensor* keyInput) {
        mRopeKey = std::make_shared<RopeKey>();
        mRopeKey->queryInput = queryInput;
        mRopeKey->keyInput = keyInput;
        mRopeKey->query = query;
        mRopeKey->key = key;
        return mRopeKey;
    }
    std::shared_ptr<RopeKey> takeRopeKey(const Tensor* query, const Tensor* key, const Tensor* value,
                                         AttentionBufExecution* consumer) {
        if (!mRopeKey || mRopeKey->query != query || mRopeKey->key != key) {
            return nullptr;
        }
        mRopeKey->consumer = consumer;
#ifdef MNN_LOW_MEMORY
        if (value && !mFusedProjs.empty()) {
            mFusedProjs.back()->tryValueCache(value, mRopeKey);
        }
#endif
        return std::move(mRopeKey);
    }
#endif
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY) && defined(MNN_SUPPORT_TRANSFORMER_FUSE)
    // Only the matching projection keeps the offer alive after resize.
    struct Fp8AttentionOutput {
        const Tensor* tensor = nullptr;
        bool claimed = false;
        bool packed = false;
    };
    std::weak_ptr<Fp8AttentionOutput> offerFp8AttentionOutput(const Tensor* output) {
        mAttentionOutput = std::make_shared<Fp8AttentionOutput>();
        mAttentionOutput->tensor = output;
        return mAttentionOutput;
    }
    std::shared_ptr<Fp8AttentionOutput> takeFp8AttentionOutput(const Tensor* input) {
        if (mAttentionOutput && mAttentionOutput->tensor == input) {
            mAttentionOutput->claimed = true;
            return std::move(mAttentionOutput);
        }
        return nullptr;
    }
#endif
    // True when two tensors share backing memory. Not static because the span
    // depends on the backend's fp16 mode; under-reporting misses aliases.
    bool tensorsOverlap(const Tensor* a, const Tensor* b) const;

    // LinearAttention gate/beta fold, declared by the exported
    // LinearAttentionParam (gate_fold). The op fills the request from its param;
    // the backend only re-homes the raw a/b inputs.
    struct LinearAttnFoldRequest {
        const Tensor* gate = nullptr;   // LinearAttention inputs[1]
        const Tensor* beta = nullptr;   // LinearAttention inputs[2]
        int numHeads = 0;
        const Tensor* rawA = nullptr;   // bound instead of gate
        const Tensor* rawB = nullptr;   // bound instead of beta
        std::vector<float> gateCoef;    // -exp(A_log)[h]
        std::vector<float> gateBias;    // dt_bias[h]
        bool gateFolded = false;
        bool betaFolded = false;
        // Set by LinearAttention when the model carries gate_fold in its param.
        bool exportFold = false;
    };
    void registerLinearAttnFold(LinearAttnFoldRequest* req) {
        mLinearAttnFolds.push_back(req);
    }
    ErrorCode applyLinearAttnGateFolds(); // called in onResizeEnd

    void clearConv1x1Map() {
        mFusedProjs.clear();
        mLinearAttnFolds.clear();
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
        mRopeKey.reset();
#endif
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY) && defined(MNN_SUPPORT_TRANSFORMER_FUSE)
        mAttentionOutput.reset();
#endif
    }
private:
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    std::shared_ptr<RopeKey> mRopeKey;
#endif
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY) && defined(MNN_SUPPORT_TRANSFORMER_FUSE)
    std::shared_ptr<Fp8AttentionOutput> mAttentionOutput;
#endif
    BackendConfig::MemoryMode mMemoryMode;
    // Export-time fused projections, in resize order
    std::vector<FusedProjFusionHost*> mFusedProjs;
    std::vector<LinearAttnFoldRequest*> mLinearAttnFolds;
private:
    MetalRuntimeAllocator::MetalBufferAlloc mEmptyMem;
    id<MTLCommandBuffer> getCommandBufferForNet() const;
    id<MTLComputeCommandEncoder> encoder_net() const;
    mutable id<MTLCommandBuffer> _commandBuffer = nil;
    mutable bool mWaitForCompletedHandlers = false;
    // Last command buffer committed by THIS backend; onResizeBegin waits on
    // it before resetting the allocator.
    mutable id<MTLCommandBuffer> mLastOwnCommandBuffer = nil;
#ifdef MNN_EXPERT_STREAMING
    mutable bool mDroppedCommand = false;
#endif
    mutable std::queue<id<MTLBuffer>> mHoldBuffers;

    id<MTLCommandQueue> _commandQueue;

    // QoS override state for the encode/commit window (see onExecuteBegin).
    // qos_class_t stored opaque so this header needs no platform include.
    mutable bool mQosBoosted = false;
    mutable unsigned int mQosPrevClass = 0;
    mutable int mQosPrevRelPri = 0;

#ifdef MNN_EXPERT_STREAMING
    void flushPendingExpert(bool endOfRun = false) const;
    friend struct MetalWeightStreamingResource;
    // Non-owning, bound only while loading this op, including its nested creators and final clone.
    struct MetalWeightStreamingResource* mRearranging = nullptr;
#endif
    const MetalRuntime* mRuntime;
    mutable NSUInteger mEncoderCount = 0;

    mutable id<MTLComputeCommandEncoder> mComputeEncoder = nil;
    std::shared_ptr<BufferAllocator> mBufferPool;
    std::shared_ptr<BufferAllocator> mBufferPoolShapeImmutable;
    std::atomic<bool> mGPUEnabledSwitch;
    id<NSObject> mForegroundObserver;
    id<NSObject> mBackgroundObserver;

private:
    void _resetDynamicMemory() const;
    CopyPipeline _makeCopyInfo(const Tensor *src, const Tensor *dst, id<MTLBuffer> shape, int castType) const;
    void setUpGPUEnabledSwitch();
    void removeNotificationsObservers();

    mutable id<MTLBuffer> mHostBuffer = nullptr;
    // staging ring for queued host->device uploads: each slot remembers the
    // command buffer that consumes it so reuse never races in-flight GPU reads
    struct UploadStagingSlot {
        id<MTLBuffer> buffer = nil;
        id<MTLCommandBuffer> lastUse = nil;
    };
    mutable std::vector<UploadStagingSlot> mUploadStagingRing;
    // hostmask: 0: no host, 1: src is host, 2: dst is host
    void onCopyDeviceToDevice(const Tensor *src, const Tensor *dst, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> shape, int hostmask = 0) const;
    bool mUseFloatAsFp16;
    bool mIsIphone = false;
    BufferAllocator* mCurrentAllocator = nullptr;
    std::shared_ptr<BufferAllocator> mExecutionBufferPool;
#ifdef MNN_EXPERT_STREAMING
    std::unique_ptr<struct MetalRoutePrefetchHub> mRoutePrefetchHub;
    std::unique_ptr<class MetalExpertExecutor> mExpertExecutor;
#endif
#if MNN_METAL_OP_PROFILE
    mutable std::string mCurProfileName;
    // MTLCounterSampleBuffer-based per-encoder GPU timing; falls back to
    // whole-buffer timing when stage-boundary sampling is unsupported or
    // MNN_METAL_OP_PROFILE_LEGACY=1.
    bool mProfileCounterMode = false;
    struct ProfilePendingSample {
        int index;         // startOfEncoderSampleIndex; end = index + 1
        std::string name;
    };
    mutable id<MTLCounterSampleBuffer> mProfileSampleBuffer = nil;
    mutable int mProfileSampleCursor = 0;
    mutable int mProfileCurSampleIndex = -1;  // sample index of the live encoder
    mutable std::vector<ProfilePendingSample> mProfilePendingSamples;
    // Sample buffers filled up mid-command-buffer, waiting for resolution at commit.
    struct ProfileSealedBuffer {
        id<MTLCounterSampleBuffer> buffer;
        int usedCount;
        std::vector<ProfilePendingSample> samples;
    };
    mutable std::vector<ProfileSealedBuffer> mProfileSealedBuffers;
    id<MTLCounterSampleBuffer> profileAcquireSampleBuffer() const;
#endif

};


/** Metal creator register */
template <class T>
class MetalCreatorRegister {
public:
    /**
     * @brief initializer. register T creator for given op type.
     * @param type  given op type.
     */
    MetalCreatorRegister(OpType type) {
        T *test = new T;
        MetalBackend::addCreator(type, test);
    }
};

#ifdef MNN_EXPERT_STREAMING
class MetalExpertWeightCache;
struct MetalWeightStreamingResource final : WeightStreamingResource, StaticWeightMapping {
    explicit MetalWeightStreamingResource(WeightStreamingPolicy& ownerPolicy)
        : WeightStreamingResource(MNN_FORWARD_METAL), policy(ownerPolicy) {}
    // The owning policy outlives this resource, including during rearrangement on cloned backends.
    WeightStreamingPolicy& policy;
    ErrorCode prepare(Backend& backend, const std::vector<const Op*>& banks, const std::string& source) override;
    StaticWeightMapping* staticMapping() override { return this; }
    void begin(Backend& backend) override;
    void end(Backend& backend, bool keep) override;
    ErrorCode finish(Backend& backend, const OffloadWeights& weights) override;

    std::shared_ptr<MetalExpertWeightCache> cache;
    // Validate repeated bank registrations across static pipelines during loading only.
    std::map<const PackedBank*, std::vector<int64_t>> bankSegments;
    std::unique_ptr<BufferAllocator> allocator;
    std::vector<std::shared_ptr<MetalRuntimeAllocator::MetalBufferAlloc>> blocks;

    // Each writer/reader traverses the same static pipelines serially. Owner IDs are part of the file format.
    uint32_t owner = 0, slot = 0, layoutSlot = 0;
    bool tied = false;
    MetalBackend::WeightCheckpoint start {};
    std::vector<std::pair<MemChunk, size_t>> pending;
    std::set<const OffloadWeights::StaticBinding*> bindingsUsed;
    std::set<const OffloadWeights::QuantLayout*> layoutsUsed;
};
#endif

} // namespace MNN

#define REGISTER_METAL_OP_CREATOR(name, opType)     \
    void ___##name##__##opType##__() {              \
        MetalBackend::addCreator(opType, new name); \
    }

#define REGISTER_METAL_OP_TRANSFORMER_CREATOR(name, opType)     \
    void ___##name##__##opType##__() {              \
        MetalBackend::addCreator(opType, new name); \
    }

#if MNN_METAL_OP_PROFILE
// Register a cloned execution's op name for per-op GPU profiling.
// Must be called inside each MetalExecution subclass's onClone (op carries the type).
#define MNN_METAL_PROFILE_REGISTER_CLONE(bn, op, dstExe)                                       \
    do {                                                                                        \
        if ((dstExe) != nullptr && (op) != nullptr) {                                           \
            static_cast<MNN::MetalBackend*>(bn)->profileRegisterOp((dstExe),                     \
                                                                   MNN::EnumNameOpType((op)->type())); \
        }                                                                                       \
    } while (0)
#else
#define MNN_METAL_PROFILE_REGISTER_CLONE(bn, op, dstExe)
#endif

#endif /* MNN_METAL_ENABLED */
#endif /* MetalBackend_hpp */
