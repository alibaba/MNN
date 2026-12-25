#ifndef MNN_CANN_UNARY_HPP
#define MNN_CANN_UNARY_HPP

#include <vector>

#include "../backend/CANNExecutionBackend.hpp"
#include "core/Execution.hpp"

namespace MNN {
namespace CANN {

class CANNUnary : public Execution {
public:
    static CANNUnary* create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                             const std::vector<Tensor*>& outputs);

    explicit CANNUnary(CANNExecutionBackend* backend, uint32_t unaryMode = 0);
    virtual ~CANNUnary() = default;

    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;

private:
    uint32_t mUnaryMode = 0; // 0 = SILU, 1 = SIGMOID
};

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_UNARY_HPP
