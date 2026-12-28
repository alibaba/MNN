#ifndef MNN_CANN_EXECUTION_BACKEND_HPP
#define MNN_CANN_EXECUTION_BACKEND_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "CANNRuntime.hpp"
#include "core/Backend.hpp"
#include "core/BufferAllocator.hpp"
#include "core/TensorUtils.hpp"

namespace MNN {
namespace CANN {

class CANNExecutionBackend : public Backend {
public:
    CANNExecutionBackend(const CANNRuntime* runtime, const BackendConfig* config);
    virtual ~CANNExecutionBackend();

    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op) override;

    virtual void onResizeBegin() override;
    virtual ErrorCode onResizeEnd() override;

    virtual void onExecuteBegin() const override;
    virtual void onExecuteEnd() const override;

    virtual const Runtime* getRuntime() override { return mRuntime; }

    virtual MemObj* onAcquire(const Tensor* tensor, StorageType storageType) override;
    virtual bool onClearBuffer() override;
    virtual void onCopyBuffer(const Tensor* srcTensor, const Tensor* dstTensor) const override;
    virtual int onSync(Tensor::MapType mtype, bool toCpu, const Tensor* dstTensor) override;
    virtual bool onCanShareBuffer(const Tensor* src, const Tensor* dst) const override;

    const CANNRuntime* cannRuntime() const { return mRuntime; }
    ErrorCode pushCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs, const int* bankIds,
                      int numBanks, const int32_t cmd[16],
                      uint32_t vmKind = static_cast<uint32_t>(CANNVmKind::Default)) const;

    // Unified (bankId, byteOffset) addressing inside the 64 MiB ION Page Pool.
    static const CANNIonBank* getBank(const Tensor* tensor);
    static int getBankId(const Tensor* tensor);
    static uint32_t getOffset(const Tensor* tensor);
    static uint8_t* getHostPtr(const Tensor* tensor);
    static size_t getElementBytes(const Tensor* tensor);
    static size_t getTensorBytes(const Tensor* tensor);
    static void getCpuTensorBytesAndPack(const Tensor* cpuTensor, const Backend* cpuBn, int& outBytes, int& outPack);

    // FP32 <-> FP16 helpers (ARM NEON accelerated on aarch64)
    static uint16_t floatToHalfScalar(float f);
    static float halfToFloatScalar(uint16_t h);
    static void fp32ToFp16(const float* src, uint16_t* dst, size_t count);
    static void fp16ToFp32(const uint16_t* src, float* dst, size_t count);

    static inline int32_t floatToBits(float f) {
        int32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        return bits;
    }

private:
    const CANNRuntime* mRuntime = nullptr;
    // Per-Backend MNN standard dynamic pool (borrows/returns chunks via CANNRuntime::mDynamicParentAllocator).
    std::unique_ptr<EagerBufferAllocator> mDynamicAllocator;
    // Latches true if static weight allocation hits the OS ION quota, keeping remaining tail layers contiguous on CPU.
    bool mTailFallbackToCpu = false;
};

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_EXECUTION_BACKEND_HPP
