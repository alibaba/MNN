#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef HexagonAttention_hpp
#define HexagonAttention_hpp

#include "core/AttentionState.hpp"
#include "core/OpCommonUtils.hpp"
#include "HexagonExecution.hpp"
#include "HexagonKVCache.hpp"

namespace MNN {

class HexagonAttention : public HexagonExecution {
public:
    HexagonAttention(Backend *backend, const Op *op);
    virtual ~HexagonAttention();
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;
    bool onBindState(StateEntry& entry) override {
        return entry.acquireStorage(mKVStorage, createKVStorage<HexagonKVCache>);
    }
    static Execution* create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                             const std::vector<Tensor*>& outputs);
private:
    ErrorCode onBuildCmd(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs,
                         std::vector<HexagonCommand>& dst) override;
    ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    ErrorCode ensurePageTableCapacity(int pageCount);
    void updatePageTable();

    float attentionScale(int headDim) const;
    std::shared_ptr<Tensor> mWorkspace;
    std::shared_ptr<Tensor> mPageTable;
    bool mUseGeneratedCausalMask = false;
    bool mVisionState = false;
    bool mKvCache = true;
    bool mOutputC4 = false;
    std::shared_ptr<HexagonKVCache> mKVStorage;
    int mPageTableCapacity = 0;
    int mSyncedPageCount = 0;
    uint64_t mSyncedPageGeneration = (uint64_t)-1;
};

} // namespace MNN

#endif /* HexagonAttention_hpp */
#endif // MNN_SUPPORT_TRANSFORMER_FUSE
