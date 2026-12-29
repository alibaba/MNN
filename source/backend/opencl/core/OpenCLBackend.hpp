//
//  OpenCLBackend.hpp
//  MNN
//
//  Created by MNN on 2019/01/31.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef OpenCLBackend_hpp
#define OpenCLBackend_hpp

#include "core/Backend.hpp"
#include "MNN_generated.h"
#include <MNN/ErrorCode.hpp>

#include <atomic>
#include <list>
#include <mutex>
#include <set>
#include <vector>
#include "core/BufferAllocator.hpp"
#include "backend/opencl/core/BufferPool.hpp"
#include "backend/opencl/core/MmapPool.hpp"
#include "backend/opencl/core/ImageBufferConvertor.hpp"
#include "backend/opencl/core/BufferConvertor.hpp"
#include "backend/opencl/core/ImagePool.hpp"
#include "core/Macro.h"
#include "backend/opencl/core/OpenCLRunningUtils.hpp"
#include "half.hpp"
#define MNN_USER_SET_DEVICE
#include "MNN/MNNSharedContext.h"

#ifdef ENABLE_OPENCL_TIME_PROFILER
#define MNN_OPEN_TIME_TRACE
#include <MNN/AutoTime.hpp>
#endif

namespace MNN {
namespace OpenCL {
struct TuneInfo;
struct RecordUpdateInfo{
    std::vector<cl_array_arg_qcom> update_kernel_args;
    std::vector<cl_workgroup_qcom> update_global_size;
    std::vector<cl_workgroup_qcom> update_local_size;
};
struct RecordInfo{
    cl_recording_qcom record;
    std::vector<RecordUpdateInfo*> updateInfo;
};
class OpenCLBackend;

class CLRuntime : public Runtime {
public:
    CLRuntime(const Backend::Info& info);
#if defined(MNN_EXPERT_STREAMING) && !defined(MNN_OPENCL_BUFFER_CLOSED)
    ErrorCode onGetExpertWeightLayout(const BackendConfig&, ExpertWeightLayout& layout) const override;
#endif
    virtual ~CLRuntime();

    virtual Backend* onCreate(const BackendConfig* config, Backend* origin) const override;
    virtual void onReset(int numberThread, const BackendConfig* config, bool full) override;
    virtual void onGabageCollect(int level) override;
    virtual float onGetMemoryInMB() override;
    virtual std::pair<const void*, size_t> onGetCache() override;
    virtual bool onSetCache(const void* buffer, size_t size) override;
    bool isCLRuntimeError();
    int onGetRuntimeStatus(RuntimeStatus statusEnum) const override;
    float onGetLastGpuTimeMs() const override { return mLastGpuTimeMs; }
    virtual bool onMeasure(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs, const MNN::Op* op,
                           OpInfo& dstInfo) const override;
    virtual void onMaskOpReady(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                               const MNN::Op* op) override;
    // The dynamic pools live on OpenCLBackend, not here, so onGetMemoryInMB has to ask the live
    // backends for them. Backends register on construction and drop out on destruction.
    void onBackendCreate(OpenCLBackend* backend) const;
    void onBackendRelease(OpenCLBackend* backend) const;
    void convertToDevice(const Tensor* srcTensor, const Tensor* dstTensor, MNN_DATA_FORMAT data_format, int precision,
                         int backend_memtype, bool svmFlag = false, int memtype = MNN_FORWARD_CPU) const;
    void markExecutionFailed(const char* info) const;
    bool convertFromDevice(const Tensor* srcTensor, const Tensor* dstTensor, MNN_DATA_FORMAT data_format, int precision,
                           int backend_memtype, bool svmFlag = false, int memtype = MNN_FORWARD_CPU) const;
    void copyBetweenDevice(const Tensor* srcTensor, const Tensor* dstTensor, int precision, int backend_memtype) const;

private:
    Backend::Info mInfo;
    std::shared_ptr<OpenCLRuntime> mOpenCLRuntime;
    std::shared_ptr<ImagePool> mImagePool;
    std::shared_ptr<BufferPool> mBufferPool;
    mutable std::shared_ptr<MmapPool> mMmapPool;
    mutable bool mUseMmapPool = true;
    BackendConfig::PrecisionMode mPrecision;
    BackendConfig::MemoryMode mMemory;
    bool mCLRuntimeError = false;
    mutable float mLastGpuTimeMs = -1.0f;
    // Scoped like pExecutionStatus so backends sharing this Runtime agree on clearing a late error mark.
    mutable std::atomic<bool> mResetStatusOnNextExecute{true};
    mutable std::set<OpenCLBackend*> mBackends;
    mutable std::mutex mBackendMutex;

    friend class OpenCLBackend;
    TuneInfo* mTunedInfo;
};


class OpenCLBackend : public Backend {
public:
    OpenCLBackend(BackendConfig::PrecisionMode precision, BackendConfig::MemoryMode memory, int gpuMode, const CLRuntime *runtime);
    ~OpenCLBackend();

    OpenCLRuntime *getOpenCLRuntime();
    virtual Backend::MemObj* onAcquire(const Tensor *nativeTensor, StorageType storageType) override;
    bool onCanShareBuffer(const Tensor* source, const Tensor* view) const override;
    virtual bool onClearBuffer() override;
#if defined(MNN_EXPERT_STREAMING) && !defined(MNN_OPENCL_BUFFER_CLOSED)
    WeightStreamingResource* onCreateWeightStreamingResource() override;
#endif

    virtual Execution *onCreate(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs,
                                const MNN::Op *op) override;

    virtual void onResizeBegin() override;
    virtual ErrorCode onResizeEnd() override;

    virtual void onExecuteBegin() const override;
    virtual void onExecuteEnd() const override;

    virtual int onSync(Tensor::MapType mtype, bool toCpu, const Tensor* dstTensor) override;

    virtual void onCopyBuffer(const Tensor *srcTensor, const Tensor *dstTensor) const override;

    class Creator {
    public:
        virtual ~Creator() = default;
        virtual Execution *onCreate(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &output, const MNN::Op *op, Backend *backend) const = 0;
    };

    static bool addCreator(std::pair<OpType, GpuMemObject> t, Creator *c);

    BufferPool *getBufferPool() const {
        return mBufferPool;
    }

    // Bytes held by this backend's dynamic pools. Reported through CLRuntime::onGetMemoryInMB,
    // which otherwise only sees the static weight pool it owns.
    size_t dynamicMemorySize() const;

    std::shared_ptr<MmapPool> getStaticAllocatorMMap() const {
        if(mCLRuntime->mUseMmapPool){
            return mCLRuntime->mMmapPool;
        }
        return nullptr;
    }
    virtual bool onSelectDynamicAllocator(int index, int maxIndex) override;

    BackendConfig::PrecisionMode getPrecision() const {
        return mPrecision;
    }

    GpuMemObject getMemoryType() const {
        return mMemType;
    }

    BackendConfig::MemoryMode getMemory() const {
        return mMemory;
    }
    
    float getBytes(const Tensor* tensor);
    DataType getDataType(const Tensor* tensor) const;

    cl_channel_type fpType();
    int fpBytes();
    
    void enqeueRecord() const;
    void releaseRecord();
    bool isUseRecordQueue(){
        return mUseRecordQueue;
    }
    void onFallback() override {
        // Cached and cloned CPU executions can bypass our onCreate fallback checks.
        requirePerOpRecording();
    }
    void requirePerOpRecording() {
        mDivideOpRecord = true;
    }
    CLTuneLevel getCLTuneLevel() {
        return mTuneLevel;
    }
    void addRecord(cl_recording_qcom record, const std::vector<RecordUpdateInfo*>& updateInfo);
    void recordKernel2d(const std::shared_ptr<KernelWrap> &kernel, const std::vector<uint32_t> &gws, const std::vector<uint32_t> &lws, RecordUpdateInfo *updateInfo = nullptr);
    void recordKernel3d(const std::shared_ptr<KernelWrap> &kernel, const std::vector<uint32_t> &gws, const std::vector<uint32_t> &lws, RecordUpdateInfo *updateInfo = nullptr);
    void startRecord(cl_recording_qcom &recording);
    void endRecord(cl_recording_qcom &recording, bool flag = false);

    bool isCreateError() const;
    void markExecutionFailed(const char* info) const;
    virtual void* onMapTensor(Tensor::MapType mtype, Tensor::DimensionType dtype, const Tensor* srcTensor) override;
    virtual bool onUnmapTensor(Tensor::MapType mtype, Tensor::DimensionType dtype, const Tensor* dstTensor, void* mapPtr) override;
    virtual const Runtime* getRuntime() override;

private:
    void copyFromDevice(const Tensor* srcTensor, const Tensor* dstTensor) const;
    void copyToDevice(const Tensor* srcTensor, const Tensor* dstTensor) const;
    void copyFromDeviceInt8(const Tensor* srcTensor, const Tensor* dstTensor) const;
    void copyToDeviceInt8(const Tensor* srcTensor, const Tensor* dstTensor) const;
    void copyBetweenDevice(const Tensor* srcTensor, const Tensor* dstTensor) const;

    bool _allocHostBuffer(int length, const Tensor* srcTensor) const;
    void setGpuMode(const int cl_mode_num);
    void _recordCLError(cl_int res, const char* info) const;
    void _recordCLErrorStrict(cl_int res, const char* info) const;
    void _resetTransientStatusIfNeeded() const;
    bool _drainDispatchError() const;

    const CLRuntime* mCLRuntime;

    std::shared_ptr<ImagePool> mImagePoolSecond;
    std::shared_ptr<BufferPool> mBufferPoolSecond;

    ImagePool* mImagePool;
    BufferPool* mBufferPool;
    std::shared_ptr<BufferExecutionPool> mExecutionBufferPool;

    std::shared_ptr<ImagePool> mImagePoolFirst;
    std::shared_ptr<BufferPool> mBufferPoolFirst;
    
    std::shared_ptr<OpenCLRuntime> mOpenCLRuntime;

    mutable std::pair<int, std::shared_ptr<cl::Buffer>> mHostBuffer;
    BackendConfig::PrecisionMode mPrecision;
    BackendConfig::MemoryMode mMemory;
    bool mIsCreateError{false};
    std::vector<RecordInfo> mRecordings;
    bool mUseRecordQueue = false;
    bool mDivideOpRecord = false;
    uint32_t mRecordNums = 0;
    uint32_t mUseRecordableQueueSize;
    friend class setRecordClose;

private:
    // Device tensors whose last upload failed or was skipped; execute is refused until the
    // caller re-uploads them, so a later round can never "succeed" over stale inputs.
    mutable std::set<const Tensor*> mUploadPending;

    // Pool of map buffers. A buffer is only recycled after its holder unmapped it; while a
    // mapping is outstanding a new map allocates its own buffer, so concurrent holders never
    // share (or free) each other's memory. pendingRelease defers freeing an in-use buffer
    // whose owner (onClearBuffer) went away, until the holder unmaps it.
    struct MapBuffer {
        void* ptr = nullptr;
        int size = 0;
        bool svm = false;
        bool inUse = false;
        bool pendingRelease = false;
    };
    std::vector<MapBuffer> mMapBuffers;
    void* allocMapTensorMemory(int length, bool svmFlag = false, cl_device_svm_capabilities svm_cap_ = 0);
    void freeMapBuffer(MapBuffer& mb);
    int mGpuMode;
    GpuMemObject mMemType = AUTO;
    CLTuneLevel mTuneLevel = Wide;

};

class setRecordClose{
public:
    setRecordClose(OpenCLBackend *bn){
        backend = bn;
        if(backend->mUseRecordQueue){
            backend->mUseRecordQueue = false;
            needRecover = true;
        }
    }
    ~setRecordClose(){
        if(needRecover){
            backend->mUseRecordQueue = true;
        }
    }

private:
    bool needRecover = false;
    OpenCLBackend* backend;
};

template <class T>
class OpenCLCreatorRegister {
public:
    OpenCLCreatorRegister(OpType type, GpuMemObject memObj) {
        T *t = new T;
        OpenCLBackend::addCreator(std::make_pair(type, memObj), t);
    }
    ~OpenCLCreatorRegister() = default;
};

#ifdef MNN_OPENCL_SEP_BUILD
#define REGISTER_OPENCL_OP_CREATOR(name, opType, memObj)  \
    OpenCLCreatorRegister<name> ___OpenCL##name##__##opType##__##memObj##__(opType, memObj)
#else
#define REGISTER_OPENCL_OP_CREATOR(name, opType, memObj)                   \
    void ___OpenCL##name##__##opType##__##memObj##__() {                   \
        static name _temp;                                                 \
        OpenCLBackend::addCreator(std::make_pair(opType, memObj), &_temp); \
    }
#endif

#ifdef MNN_OPENCL_SEP_BUILD
#define REGISTER_OPENCL_OP_CREATOR_TRANSFORMER(name, opType, memObj)  \
    OpenCLCreatorRegister<name> ___OpenCL##name##__##opType##__##memObj##__(opType, memObj)
#else
#define REGISTER_OPENCL_OP_CREATOR_TRANSFORMER(name, opType, memObj)                   \
    void ___OpenCL##name##__##opType##__##memObj##__() {                   \
        static name _temp;                                                 \
        OpenCLBackend::addCreator(std::make_pair(opType, memObj), &_temp); \
    }
#endif

template <typename T>
class TypedCreator : public OpenCLBackend::Creator {
public:
    virtual ~TypedCreator() = default;
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        return new T(inputs, op, backend);
    }
};

class CLSharedMemReleaseBuffer : public Backend::MemObj {
public:
    CLSharedMemReleaseBuffer(uint64_t sharedId, cl::Buffer *bId) {
        mSharedId = sharedId;
        mBuffer = bId;
    }
    virtual ~ CLSharedMemReleaseBuffer() {
        delete mBuffer;
    }
    uint64_t getSharedId(){
        return mSharedId;
    }
    cl::Buffer *getMem(){
        return mBuffer;
    }
private:
    uint64_t mSharedId;
    cl::Buffer *mBuffer;
};

} // namespace OpenCL
} // namespace MNN
#endif /* OpenCLBackend_hpp */
