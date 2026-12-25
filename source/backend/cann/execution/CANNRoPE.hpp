#ifndef MNN_CANN_ROPE_HPP
#define MNN_CANN_ROPE_HPP

#include <memory>
#include <vector>

#include "../backend/CANNExecutionBackend.hpp"
#include "core/Execution.hpp"

namespace MNN {
namespace CANN {

class CANNRoPE : public Execution {
public:
    struct NormResource {
        const CANNRuntime* runtime = nullptr;
        CANNMemSlice gammaSlice;
        float epsilon = 1e-6f;
        int size = 0;

        ~NormResource() {
            if (runtime && gammaSlice.valid() && !gammaSlice.isSharedConst()) {
                runtime->freeStatic(gammaSlice);
            }
        }
    };

    static CANNRoPE* create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                            const std::vector<Tensor*>& outputs);

    CANNRoPE(CANNExecutionBackend* backend, int numHead, int kvNumHead, int headDim, int ropeCutHeadDim,
             std::shared_ptr<NormResource> qNorm = nullptr, std::shared_ptr<NormResource> kNorm = nullptr,
             bool interleaved = false, bool normAfter = false, bool unitGamma = false, float unitEps = 1e-5f);
    virtual ~CANNRoPE() = default;

    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;

private:
    int mNumHead = 0;
    int mKvNumHead = 0;
    int mHeadDim = 0;
    int mRopeCutHeadDim = 0;
    std::shared_ptr<NormResource> mQNorm;
    std::shared_ptr<NormResource> mKNorm;
    bool mInterleaved = false;
    bool mNormAfter = false;
    bool mUnitGamma = false;
    float mUnitEps = 1e-5f;
};

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_ROPE_HPP
