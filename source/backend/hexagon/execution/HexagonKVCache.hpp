#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef HexagonKVCache_hpp
#define HexagonKVCache_hpp

#include "core/KVCache.hpp"
#include <stdint.h>
#include <vector>

namespace MNN {
class HexagonKVCache : private KVCache {
public:
    static constexpr const char* storageType = "MNN.Hexagon.KV";
    explicit HexagonKVCache(Backend* backend);
    using KVCache::appendLength;
    using KVCache::lastWriteOffset;
    using KVCache::visibleLength;
    int maxLength() const { return mMaxLength; }
    virtual ~HexagonKVCache();
    using KVCache::peekLengths;
    ErrorCode update(SequenceStatePolicy* meta, int seqLen);
    void onResize(int kv_num_head, int head_dim);
    void onClear();

    int pageSize() const { return mPageSize; }
    // Logical (in-use) page count. Physical pages are sticky high-water: shrinking only lowers
    // this count and never releases buffers, so page addresses and page-table contents stay
    // stable across prefill/decode switches (see resizePageCount).
    int pageCount() const { return mLogicalPages; }
    uint64_t pageGeneration() const { return mPageGeneration; }
    void setQuantMode(bool quantKey, bool quantValue, int quantStartPage = 0);
    bool quantKey() const { return mQuantKey; }
    bool quantValue() const { return mQuantValue; }
    int quantStartPage() const { return mQuantStartPage; }
    int packedKvQuantMode() const;
    const std::vector<std::shared_ptr<Tensor>>& keyPages() const { return mPastKeyPages; }
    const std::vector<std::shared_ptr<Tensor>>& valuePages() const { return mPastValuePages; }
    bool valid() const { return mValid; }

private:
    Backend* mBackend;
    int mMaxLength = 0;
    int mKvNumHead = 0;
    int mHeadDim = 0;
    // KVCache overrides
    KVBackendTraits traits() const override;
    bool isAllocated() const override;
    size_t physicalCapacity() const override;
    ErrorCode allocate(size_t targetCapacity, void* ctx) override;
    ErrorCode growAndCompact(size_t targetCapacity, size_t baseLength, const std::vector<ReserveSpan>& spans,
                             void* ctx) override;
    void clear(void* ctx) override;

    bool resizePageCount(int pageCount);
    void releasePhysicalPages();
    size_t pageKeyBytes(int pageIdx) const;
    size_t pageValueBytes(int pageIdx) const;
    int k_icP, k_ocP, v_icP, v_ocP;
    int mPageSize = 256;
    int mLogicalPages = 0;
    uint64_t mPageGeneration = 0;
    bool mQuantKey = false;
    bool mQuantValue = false;
    int mQuantStartPage = 0;
    bool mValid = true;
    std::vector<std::shared_ptr<Tensor>> mPastKeyPages;
    std::vector<std::shared_ptr<Tensor>> mPastValuePages;
};
}
#endif
#endif // MNN_SUPPORT_TRANSFORMER_FUSE
