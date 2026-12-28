#ifndef MNN_CANN_ATTENTION_HPP
#define MNN_CANN_ATTENTION_HPP

#include <cstdint>
#include <memory>
#include <vector>

#include "../backend/CANNExecutionBackend.hpp"
#include "core/Execution.hpp"
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include "core/AttentionState.hpp"
#include "core/KVCache.hpp"
#endif

namespace MNN {
namespace CANN {

class CANNAttention : public Execution {
public:
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    struct KvCacheState : public KVCache {
        static constexpr const char* storageType = "MNN.CANN.KV";
        const CANNRuntime* runtime = nullptr;
        CANNKvSlice kSlice;
        CANNKvSlice vSlice;
        int nKV = 0;
        int headDim = 0;
        int maxSeq = 0;
        bool logicalAllocated = false;

        ~KvCacheState() override { releaseIonSlices(); }

        void releaseIonSlices();
        ErrorCode ensureIonSlices(int reqNKV, int reqHeadDim);

        KVBackendTraits traits() const override;
        bool isAllocated() const override;
        size_t physicalCapacity() const override;
        ErrorCode allocate(size_t targetCapacity, void* ctx) override;
        ErrorCode growAndCompact(size_t targetCapacity, size_t unchangedPrefixLen,
                                 const std::vector<ReserveSpan>& spans, void* ctx) override;
        ErrorCode compactInPlace(const std::vector<ReserveSpan>& spans, void* ctx) override;
        ErrorCode compactOutOfPlace(size_t unchangedPrefixLen, const std::vector<ReserveSpan>& spans,
                                    void* ctx) override;
        void clear(void* ctx) override;
    };
#endif

    static CANNAttention* create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                 const std::vector<Tensor*>& outputs);

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    CANNAttention(CANNExecutionBackend* backend, float attnScale, bool kvCache, bool isKvShared = false);
    ~CANNAttention() override = default;

    ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    bool onClone(Backend* bn, const Op* op, Execution** dst) override;
    bool onBindState(StateEntry& entry) override;

private:
    float mAttnScale = 0.0f;
    bool mKvCache = true;
    bool mIsKvShared = false;
    std::shared_ptr<KvCacheState> mKvState;
#endif
};

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_ATTENTION_HPP
