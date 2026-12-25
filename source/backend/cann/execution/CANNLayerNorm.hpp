#ifndef MNN_CANN_LAYERNORM_HPP
#define MNN_CANN_LAYERNORM_HPP

#include <memory>
#include <vector>

#include "../backend/CANNExecutionBackend.hpp"
#include "core/Execution.hpp"

namespace MNN {
namespace CANN {

class CANNLayerNorm : public Execution {
public:
    struct Resource {
        const CANNRuntime* runtime = nullptr;
        CANNMemSlice gammaSlice;
        std::vector<float> hostGamma;
        std::vector<float> hostBeta;
        int gammaSize = 0;
        int axisCount = 0;
        float epsilon = 1e-5f;
        bool hasNonZeroBeta = false;

        ~Resource() {
            if (runtime && gammaSlice.valid() && !gammaSlice.isSharedConst()) {
                runtime->freeStatic(gammaSlice);
            }
        }
    };

    static CANNLayerNorm* create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                 const std::vector<Tensor*>& outputs);

    CANNLayerNorm(CANNExecutionBackend* backend, std::shared_ptr<Resource> res);
    virtual ~CANNLayerNorm() = default;

    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;

private:
    std::shared_ptr<Resource> mResource;
};

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_LAYERNORM_HPP
