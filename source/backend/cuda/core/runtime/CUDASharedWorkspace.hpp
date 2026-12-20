// Shared CUDA scratch storage for serialized asynchronous executions.
#ifndef MNN_CUDA_SHARED_WORKSPACE_HPP
#define MNN_CUDA_SHARED_WORKSPACE_HPP

#include <cuda_runtime_api.h>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include "core/Macro.h"

namespace MNN {
class CUDARuntime;
namespace CUDA {

class CUDASharedWorkspace {
public:
    class Lease {
        friend class CUDASharedWorkspace;
    public:
        Lease(CUDASharedWorkspace* workspace, size_t bytes, cudaStream_t stream) {
            if (workspace != nullptr) {
                mStatus = workspace->acquire(bytes, stream, this);
            }
        }
        ~Lease() { finish(); }
        cudaError_t status() const { return mStatus; }
        void* data() const { return mData; }
        cudaError_t finish() {
            if (mWorkspace == nullptr) {
                return mStatus;
            }
            auto* workspace = mWorkspace;
            auto error = cudaEventRecord(workspace->mEvent, mStream);
            if (error == cudaSuccess) {
                workspace->mRecorded = true;
            } else {
                // A failed record must not expose storage still in use to another lease.
                const auto syncError = cudaStreamSynchronize(mStream);
                if (syncError != cudaSuccess) {
                    workspace->mPoisoned = true;
                    error = syncError;
                }
            }
            if (mPreviousDevice != workspace->mDevice) {
                const auto restoreError = cudaSetDevice(mPreviousDevice);
                if (error == cudaSuccess) {
                    error = restoreError;
                }
            }
            mWorkspace = nullptr;
            mStatus = error;
            mLock.unlock();
            return mStatus;
        }
    private:
        CUDASharedWorkspace* mWorkspace = nullptr;
        std::unique_lock<std::mutex> mLock;
        cudaStream_t mStream = nullptr;
        void* mData = nullptr;
        int mPreviousDevice = -1;
        cudaError_t mStatus = cudaSuccess;
    };

    CUDASharedWorkspace(std::shared_ptr<CUDARuntime> runtime, int device)
        : mRuntime(std::move(runtime)), mDevice(device) {}
    ~CUDASharedWorkspace() {
        std::lock_guard<std::mutex> lock(mMutex);
        int previousDevice = -1;
        if (cudaGetDevice(&previousDevice) != cudaSuccess || cudaSetDevice(mDevice) != cudaSuccess) {
            MNN_ERROR("CUDA shared workspace device selection failed\n");
            return;
        }
        if (mRecorded) {
            const auto error = cudaEventSynchronize(mEvent);
            if (error != cudaSuccess) {
                MNN_ERROR("CUDA shared workspace completion failed: %s\n", cudaGetErrorString(error));
            }
        }
        if (mBuffer != nullptr) {
            cudaFree(mBuffer);
        }
        if (mEvent != nullptr) {
            cudaEventDestroy(mEvent);
        }
        mRuntime.reset();
        if (previousDevice != mDevice) {
            cudaSetDevice(previousDevice);
        }
    }
    size_t capacity() const {
        std::lock_guard<std::mutex> lock(mMutex);
        return mCapacity;
    }

private:
    cudaError_t acquire(size_t bytes, cudaStream_t stream, Lease* lease) {
        if (bytes == 0 || bytes > std::numeric_limits<size_t>::max() - 255) {
            return cudaErrorInvalidValue;
        }
        const size_t capacity = (bytes + 255) & ~size_t(255);
        std::unique_lock<std::mutex> lock(mMutex);
        if (mPoisoned) {
            return cudaErrorUnknown;
        }
        int previousDevice = -1;
        auto error = cudaGetDevice(&previousDevice);
        if (error != cudaSuccess) {
            return error;
        }
        if (previousDevice != mDevice) {
            error = cudaSetDevice(mDevice);
            if (error != cudaSuccess) {
                return error;
            }
        }
        // Every failure before enqueue restores the caller's device and keeps the previous allocation.
        const auto fail = [&](cudaError_t result) {
            if (previousDevice != mDevice) {
                cudaSetDevice(previousDevice);
            }
            return result;
        };
        if (mEvent == nullptr) {
            error = cudaEventCreateWithFlags(&mEvent, cudaEventDisableTiming);
            if (error != cudaSuccess) {
                return fail(error);
            }
        }
        if (capacity > mCapacity) {
            void* buffer = nullptr;
            error = cudaMalloc(&buffer, capacity);
            if (error != cudaSuccess) {
                if (error == cudaErrorMemoryAllocation) {
                    cudaGetLastError();
                }
                return fail(error);
            }
            if (mRecorded) {
                error = cudaEventSynchronize(mEvent);
                if (error != cudaSuccess) {
                    cudaFree(buffer);
                    return fail(error);
                }
            }
            if (mBuffer != nullptr) {
                error = cudaFree(mBuffer);
                if (error != cudaSuccess) {
                    mPoisoned = true;
                    cudaFree(buffer);
                    return fail(error);
                }
            }
            mBuffer = buffer;
            mCapacity = capacity;
        }
        if (mRecorded) {
            // Handle zero may represent a different per-thread default stream.
            error = cudaStreamWaitEvent(stream, mEvent, 0);
            if (error != cudaSuccess) {
                return fail(error);
            }
        }
        lease->mWorkspace = this;
        lease->mLock = std::move(lock);
        lease->mStream = stream;
        lease->mData = mBuffer;
        lease->mPreviousDevice = previousDevice;
        return cudaSuccess;
    }

    std::shared_ptr<CUDARuntime> mRuntime;
    mutable std::mutex mMutex;
    void* mBuffer = nullptr;
    size_t mCapacity = 0;
    cudaEvent_t mEvent = nullptr;
    bool mRecorded = false;
    bool mPoisoned = false;
    int mDevice;
};

} // namespace CUDA
} // namespace MNN
#endif
