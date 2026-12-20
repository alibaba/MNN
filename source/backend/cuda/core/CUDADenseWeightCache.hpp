//
// CUDA-private owners and bounded accounting for opt-in Dense weight expansion.
// No Tensor lookup, allocation registry, Resource sharing, or RuntimeWrapper ownership.
//
#ifndef MNN_CUDA_DENSE_WEIGHT_CACHE_HPP
#define MNN_CUDA_DENSE_WEIGHT_CACHE_HPP
#include <cstddef>
#include <memory>
#include <cuda_runtime_api.h>
namespace MNN {
class BufferAllocator;
class CUDARuntime;
namespace CUDA {
class CUDACopyStaging;
struct DenseWeightCacheOwners {
    std::shared_ptr<BufferAllocator> staticPool;
    std::shared_ptr<CUDARuntime> runtime;
    std::shared_ptr<CUDACopyStaging> state;
    int device = -1;
};
enum class DenseWeightCacheAdmission {
    Reserved,
    Declined,
    InvalidConfiguration,
    Poisoned
};
// Call only after exact CACHE=1 and the original auto-headroom guards.
// CPU-only accounting; pending and ready reservations share one runtime cap.
DenseWeightCacheAdmission reserveDenseWeightCache(const DenseWeightCacheOwners& owners,
                                                  size_t bytes, size_t freeBytes, size_t totalBytes);
void releaseDenseWeightCache(const DenseWeightCacheOwners& owners, size_t bytes);
void poisonDenseWeightCache(const DenseWeightCacheOwners& owners, cudaError_t firstError);
bool denseWeightCachePoisoned(const DenseWeightCacheOwners& owners);
} // namespace CUDA
} // namespace MNN
#endif
