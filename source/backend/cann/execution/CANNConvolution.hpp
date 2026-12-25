#ifndef MNN_CANN_CONVOLUTION_HPP
#define MNN_CANN_CONVOLUTION_HPP

#include <cstdint>
#include <memory>
#include <vector>

#include "../backend/CANNExecutionBackend.hpp"
#include "core/Execution.hpp"

namespace MNN {
namespace CANN {

class CANNConvolution : public Execution {
public:
    struct Chunk {
        CANNMemSlice slice;
        uint32_t wOff = 0;
        uint32_t sOff = 0;
        int32_t zOff = -1;
        int32_t bOff = -1;
        uint32_t w8MetaOff = 0;
        int nStart = 0;
        int nCount = 0;
    };

    struct Resource {
        const CANNRuntime* runtime = nullptr;
        std::vector<Chunk> chunks;
        int K = 0;
        int N = 0;
        bool isW8A8 = false;
        bool fuseSwiGLU = false;

        ~Resource() {
            if (runtime) {
                for (auto& c : chunks) {
                    if (c.slice.valid()) {
                        runtime->freeStatic(c.slice);
                    }
                }
            }
        }
    };

    static CANNConvolution* create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                   const std::vector<Tensor*>& outputs);
    static CANNConvolution* createFusedGateUp(CANNExecutionBackend* backend, const Op* gateOp, const Op* upOp);

    // Shared Block-64 INT4 / W8A8 fractal / W4A8 metadata packers reused by CANNIndexedLinear (-O3 compiled).
    static void packB64Int4Range(const uint8_t* srcInt4, const float* srcAlpha, const uint16_t* srcAlphaH, int nBase,
                                 int nStart, int nEnd, int K, int alphaPerRow, bool asymmetric, uint8_t* dstPacked,
                                 uint16_t* dstScaleFp16, uint16_t* dstZeroFp16);
    static void packW8A8Range(const uint8_t* srcInt4, const int8_t* srcSymInt8, const float* srcAlpha,
                              const uint16_t* srcAlphaH, int nBase, int nStart, int nEnd, int K, int alphaPerRow,
                              bool asymmetric, int8_t* dstPacked, uint16_t* dstScaleFp16);
    static void buildW4A8Meta(const uint16_t* sDst, int nCount, int nPad, int K, bool hasZero, uint16_t* metaDst);

    CANNConvolution(CANNExecutionBackend* backend, std::shared_ptr<Resource> res);
    virtual ~CANNConvolution() = default;

    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;

private:
    std::shared_ptr<Resource> mResource;
};

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_CONVOLUTION_HPP
