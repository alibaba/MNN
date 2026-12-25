#ifndef MNN_CANN_TOPKV2_HPP
#define MNN_CANN_TOPKV2_HPP

#include <memory>
#include <vector>

#include "../backend/CANNExecutionBackend.hpp"
#include "core/Execution.hpp"

namespace MNN {
namespace CANN {

class CANNTopKV2 : public Execution {
public:
    static CANNTopKV2* create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                              const std::vector<Tensor*>& outputs);

    explicit CANNTopKV2(CANNExecutionBackend* backend);
    virtual ~CANNTopKV2();

    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;

private:
    CANNMemSlice mSharedBias;
    CANNKvSlice mDynamicBias;
    size_t mDynamicBiasBytes = 0;
};

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_TOPKV2_HPP
