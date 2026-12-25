#ifndef MNN_CANN_INDEXED_LINEAR_HPP
#define MNN_CANN_INDEXED_LINEAR_HPP

#include <cstdint>
#include <memory>
#include <vector>

#include "../backend/CANNExecutionBackend.hpp"
#include "core/Execution.hpp"

namespace MNN {
namespace CANN {

class CANNIndexedLinear : public Execution {
public:
    struct Resource {
        const CANNRuntime* runtime = nullptr;
        CANNMemSlice slice;
        CANNMemSlice gammaSlice;
        int E = 0;
        int K = 0;
        int N = 0;
        uint32_t expertStride = 0;
        uint32_t sRelOff = 0;
        int32_t zRelOff = -1;
        uint32_t w8MetaRelOff = 0;
        bool hasZero = false;
        bool isW8A8 = false;
        bool denseFused = false;
        bool hasLn = false;
        float lnEps = 1e-6f;
        bool fuseSwiGLU = false;
        int inputMode = 0;
        int routeWeight = 0;
        float routeScale = 1.0f;

        ~Resource() {
            if (runtime && slice.valid()) {
                runtime->freeStatic(slice);
            }
            if (runtime && gammaSlice.valid() && !gammaSlice.isSharedConst()) {
                runtime->freeStatic(gammaSlice);
            }
        }
    };

    static CANNIndexedLinear* create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                     const std::vector<Tensor*>& outputs);

    CANNIndexedLinear(CANNExecutionBackend* backend, std::shared_ptr<Resource> res);
    virtual ~CANNIndexedLinear() = default;

    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;

private:
    std::shared_ptr<Resource> mResource;
    std::shared_ptr<Tensor> mNormTmp;
};

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_INDEXED_LINEAR_HPP
