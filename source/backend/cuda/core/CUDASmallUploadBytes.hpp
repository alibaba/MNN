// Bounded byte identity for the privately owned CUDA upload staging buffer.
#ifndef MNN_CUDA_SMALL_UPLOAD_BYTES_HPP
#define MNN_CUDA_SMALL_UPLOAD_BYTES_HPP
#include <cstddef>
#include <cstring>
namespace MNN { namespace CUDA {
class CUDASmallUploadBytes {
public:
    bool matches(const void* source, size_t size) const {
        return source && size > 0 && size == mSize && size <= sizeof(mData) &&
               std::memcmp(mData, source, size) == 0;
    }
    void remember(const void* source, size_t size) {
        mSize = 0;
        if (source && size > 0 && size <= sizeof(mData)) {
            std::memcpy(mData, source, size);
            mSize = size;
        }
    }
    void invalidate() { mSize = 0; }
private:
    unsigned char mData[64];
    size_t mSize = 0;
};
}}
#endif
