#ifndef MNN_CANN_BINARY_HPP
#define MNN_CANN_BINARY_HPP

#include <cstdint>
#include <vector>

#include "../backend/CANNExecutionBackend.hpp"
#include "core/Execution.hpp"

namespace MNN {
namespace CANN {

class CANNBinary : public Execution {
public:
    static CANNBinary* create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                              const std::vector<Tensor*>& outputs);

    CANNBinary(CANNExecutionBackend* backend, uint32_t vmOpcode);
    virtual ~CANNBinary() = default;

    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;

private:
    uint32_t mVmOpcode = 0;
};

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_BINARY_HPP
