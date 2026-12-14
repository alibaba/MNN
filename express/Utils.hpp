//
//  Utils.hpp
//  MNN
//
//  Created by MNN on 2019/07/26.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef Utils_hpp
#define Utils_hpp
#include <MNN/expr/Expr.hpp>
#include "Type_generated.h"
#include "MNN_generated.h"
#include <MNN/expr/Executor.hpp>
#include "core/AutoStorage.h"
#include "core/MNNMemoryUtils.h"
#include <mutex>
namespace MNN {
class Session;
namespace Express {
struct HostReadbackPool {
    static constexpr size_t kMinCacheBytes = 64 * 1024;
    static constexpr size_t kMaxCacheBytes = 16 * 1024 * 1024;
    static constexpr size_t kMaxEntries = 4;
    struct Entry {
        uint8_t* ptr = nullptr;
        size_t capacity = 0;
    };
    std::mutex mutex;
    std::vector<Entry> entries;
    ~HostReadbackPool() {
        for (auto& e : entries) {
            if (e.ptr != nullptr) {
                MNNMemoryFreeAlign(e.ptr);
            }
        }
    }
    uint8_t* acquire(size_t bytes, size_t& outCapacity) {
        if (bytes == 0) {
            outCapacity = 0;
            return nullptr;
        }
        if (bytes >= kMinCacheBytes && bytes <= kMaxCacheBytes) {
            std::lock_guard<std::mutex> lock(mutex);
            for (auto it = entries.begin(); it != entries.end(); ++it) {
                if (it->capacity >= bytes && it->capacity <= bytes * 2) {
                    uint8_t* p = it->ptr;
                    outCapacity = it->capacity;
                    entries.erase(it);
                    return p;
                }
            }
        }
        outCapacity = bytes;
        return (uint8_t*)MNNMemoryAllocAlign(bytes, MNN_MEMORY_ALIGN_DEFAULT);
    }
    void release(uint8_t* ptr, size_t capacity) {
        if (ptr == nullptr) {
            return;
        }
        if (capacity >= kMinCacheBytes && capacity <= kMaxCacheBytes) {
            std::lock_guard<std::mutex> lock(mutex);
            if (entries.size() < kMaxEntries) {
                Entry entry;
                entry.ptr = ptr;
                entry.capacity = capacity;
                entries.push_back(entry);
                return;
            }
        }
        MNNMemoryFreeAlign(ptr);
    }
};
struct Expr::Inside {
    Inside(int outputSize);
    Inside(Tensor* tensor, bool own = false);
    ~ Inside();
    std::vector<Variable::Info> mOutputInfos;
    std::vector<Tensor*> mOutputTensors;
    Executor::Requirement mReq;
    std::shared_ptr<Executor::ComputeCache> mCache;
    int mCacheOffset = 0;
    bool mInfoDirty = true;
    bool mContentDirty = true;
    bool mOwnTensor = true;
    Tensor* mHostTensor = nullptr;
    size_t mHostTensorCapacity = 0;
    std::shared_ptr<HostReadbackPool> mHostReadbackPool;
    std::shared_ptr<Backend> mHoldBackend;
};
struct Executor::DebugTools {
    TensorCallBackWithInfo before = nullptr;
    TensorCallBackWithInfo after = nullptr;
    mutable float flops = 0.0f;
};
struct Executor::SubGraph {
    std::unique_ptr<MNN::SubGraphProtoT> info;
    std::vector<std::string> depends;
};
class Executor::ComputeCache {
public:
    void setContentDirty();
    void* mapOutput(int offset, Tensor* dest);

    ~ ComputeCache();
    ComputeCache() {
        // Do nothing
    }

    ErrorCode compute();
    ErrorCode resize();
    ErrorCode resizeImpl();
    Session* getSession() {
        return mSession.get();
    }
    friend class Executor;
private:
    std::set<std::shared_ptr<Expr::Inside>> mInputInside;
    std::set<std::shared_ptr<ComputeCache>> mInputs;
    std::shared_ptr<Session> mSession;
    bool mContentDirty = true;
    bool mShapeDirty = true;
    std::vector<std::shared_ptr<BufferStorage>> mCacheBuffers;
#ifdef MNN_EXPRESS_MEMLEAK_DEBUG
    static int gInstanceCount;
#endif
};
class Utils {
public:
    static void copyInfoToTensor(Tensor* dest, const Variable::Info* source);
    static void copyTensorToInfo(Variable::Info* dest, const Tensor* source);
    static DataType convertDataType(halide_type_t type);
    static int convertFormat(Dimensionformat format);
    static Express::Dimensionformat revertFormat(int format);
    static halide_type_t revertDataType(DataType dataType);
    static bool allocMemoryForHostTensor(Tensor* dest);
    static bool releaseMemoryForHostTensor(Tensor* dest);
    static Tensor* getTensor(VARP var);
    static EXPRP makeRaster(const std::vector<VARP>& vars, const std::vector<int>& regions, const std::vector<int>& shape, halide_type_t dataType, MNN_DATA_FORMAT format);
};
class Executor::RuntimeExecuteWrap {
public:
    RuntimeExecuteWrap(const RuntimeInfo& info);
    ~ RuntimeExecuteWrap();
private:
    const RuntimeInfo& mRt;
};
} // namespace Express
} // namespace MNN
#endif
