#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include "HexagonKVCache.hpp"
#include "HexagonBackend.hpp"
#include "HexagonRuntime.hpp"
#include <algorithm>
#include <string.h>

namespace MNN {

static inline int roundUpDiv(int x, int y) {
    return (x + y - 1) / y;
}

HexagonKVCache::HexagonKVCache(Backend* backend) : mBackend(backend) {}

HexagonKVCache::~HexagonKVCache() {
    onClear();
}

void HexagonKVCache::onResize(int kv_num_head, int head_dim) {
    mKvNumHead = kv_num_head;
    k_icP = (head_dim + 31) / 32;
    v_ocP = (head_dim + 31) / 32;
    k_ocP = mPageSize / 32;
    v_icP = mPageSize / 32;
}

size_t HexagonKVCache::pageKeyBytes() const {
    return (size_t)mKvNumHead * k_icP * k_ocP * 1024 * sizeof(int16_t);
}

size_t HexagonKVCache::pageValueBytes() const {
    return (size_t)mKvNumHead * v_icP * v_ocP * 1024 * sizeof(int16_t);
}

bool HexagonKVCache::resizePageCount(int pageCount) {
    if (pageCount < 0) {
        pageCount = 0;
    }
    // Physical pages are sticky high-water: growing appends pages, shrinking only lowers the
    // logical count and never releases buffers. Releasing pages here is twice as expensive as
    // the memory it returns: (a) ~HexagonMemObj runs flushCommand(), and this runs once per
    // layer inside onExecute, chopping the next prefill's single async command dispatch into
    // per-layer blocking batches that drain the DSP pipeline (~25 ms of bubbles measured on
    // v81 Qwen3-0.6B pp512 whenever any decode crossed a page boundary first), and (b) the
    // page-generation bump forces a page-table re-upload per layer. Retained pages keep their
    // addresses, so existing page-table entries stay valid; the DSP reads params->page_count
    // (logical) entries only. Memory is bounded by the largest context ever reached, the same
    // trade llama.cpp's KV cache makes (grow-only, never moves).
    const int oldPhysical = (int)mPastKeyPages.size();
    auto hexagonBackend = static_cast<HexagonBackend*>(mBackend);
    const size_t kBytes = pageKeyBytes();
    const size_t vBytes = pageValueBytes();
    while ((int)mPastKeyPages.size() < pageCount) {
        std::shared_ptr<Tensor> key(Tensor::createDevice<int8_t>({(int)kBytes}));
        std::shared_ptr<Tensor> value(Tensor::createDevice<int8_t>({(int)vBytes}));
        bool keyAcquired = mBackend->onAcquireBuffer(key.get(), Backend::STATIC);
        bool valueAcquired = keyAcquired && mBackend->onAcquireBuffer(value.get(), Backend::STATIC);
        if (!keyAcquired || !valueAcquired) {
            if (keyAcquired) {
                mBackend->onReleaseBuffer(key.get(), Backend::STATIC);
            }
            // Pages appended by earlier iterations are already in mPastKeyPages, so the physical set
            // changed even though this call fails. Bump the generation here too: a later resize whose
            // target is <= the current physical count grows nothing and would otherwise leave those
            // pages out of the page table (the DSP would read their fd=0 entries).
            if ((int)mPastKeyPages.size() != oldPhysical) {
                ++mPageGeneration;
            }
            mValid = false;
            return false;
        }
        ::memset(HexagonBackend::getPtr(key.get()), 0, kBytes);
        ::memset(HexagonBackend::getPtr(value.get()), 0, vBytes);
        hexagonBackend->markHostInput(key.get());
        hexagonBackend->markHostInput(value.get());
        mPastKeyPages.emplace_back(std::move(key));
        mPastValuePages.emplace_back(std::move(value));
    }

    mLogicalPages = pageCount;
    mMaxLength = pageCount * mPageSize;
    k_ocP = mPageSize / 32;
    v_icP = mPageSize / 32;
    if ((int)mPastKeyPages.size() != oldPhysical) {
        // Only a physical growth changes what the DSP-side page table describes.
        ++mPageGeneration;
    }
    mValid = true;
    return true;
}

KVBackendTraits HexagonKVCache::traits() const {
    KVBackendTraits t;
    t.growthPolicy = KVGrowthPolicy::Paged;
    t.align = static_cast<size_t>(mPageSize);
    t.expandChunk = static_cast<size_t>(mPageSize);
    t.supportsCompaction = false;
    return t;
}

bool HexagonKVCache::isAllocated() const {
    return !mPastKeyPages.empty() && mLogicalPages > 0;
}

size_t HexagonKVCache::physicalCapacity() const {
    return static_cast<size_t>(mPastKeyPages.size()) * static_cast<size_t>(mPageSize);
}

ErrorCode HexagonKVCache::allocate(size_t targetCapacity, void* ctx) {
    (void)ctx;
    const int required = targetCapacity > 0 ? static_cast<int>(targetCapacity) : 1;
    if (!resizePageCount(std::max(1, roundUpDiv(required, mPageSize)))) {
        return OUT_OF_MEMORY;
    }
    return NO_ERROR;
}

ErrorCode HexagonKVCache::growAndCompact(size_t targetCapacity, size_t baseLength,
                                                const std::vector<ReserveSpan>& spans, void* ctx) {
    (void)baseLength;
    if (!spans.empty()) {
        return NOT_SUPPORT;
    }
    return allocate(targetCapacity, ctx);
}

void HexagonKVCache::clear(void* ctx) {
    (void)ctx;
    // Explicit clears only run from onResize (full-history reset) or teardown, where the command
    // queue has already been drained by onResizeBegin and ~HexagonMemObj's safety flushCommand()
    // is nearly free. Release the sticky high-water pages physically here so a session reset
    // returns the memory; the per-response shrink inside onExecute (onRealloc) stays logical-only.
    const int oldPhysical = (int)mPastKeyPages.size();
    auto hexBackend = static_cast<HexagonBackend*>(mBackend);
    while (!mPastKeyPages.empty()) {
        // DSP_OP_FLASH_ATTN writes KV pages via mPageTable rather than command->outputs(); record
        // them as dirty DSP outputs before returning them to mStaticAlloc so later host-written
        // static allocations flush any stale DSP L2 cache lines first.
        hexBackend->markHexagonOutput(mPastKeyPages.back().get());
        hexBackend->markHexagonOutput(mPastValuePages.back().get());
        mBackend->onReleaseBuffer(mPastKeyPages.back().get(), Backend::STATIC);
        mBackend->onReleaseBuffer(mPastValuePages.back().get(), Backend::STATIC);
        mPastKeyPages.pop_back();
        mPastValuePages.pop_back();
    }
    if (oldPhysical != 0) {
        ++mPageGeneration;
    }
    mLogicalPages = 0;
    mMaxLength = 0;
    mValid = true;
}

void HexagonKVCache::onClear() {
    resetCache();
}

ErrorCode HexagonKVCache::update(SequenceStatePolicy* meta, int seqLen) {
    const size_t inputRows = static_cast<size_t>(std::max(0, seqLen));
    ErrorCode code = KVCache::prepare(KVStepRequest(mBackend, meta, inputRows, 0, nullptr));
    if (code != NO_ERROR) {
        return code;
    }
    // Keep logical page count synchronized to the active window without releasing sticky physical pages.
    const int required = std::max(1, static_cast<int>(visibleLength()));
    if (!resizePageCount(std::max(1, roundUpDiv(required, mPageSize)))) {
        KVCache::abortPending();
        return OUT_OF_MEMORY;
    }
    return KVCache::commit();
}

}
#endif // MNN_SUPPORT_TRANSFORMER_FUSE
