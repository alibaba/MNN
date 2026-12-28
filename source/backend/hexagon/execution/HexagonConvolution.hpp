#ifndef HexagonConvolution_hpp
#define HexagonConvolution_hpp
#include "core/BufferAllocator.hpp"
#include "core/ConvolutionCommon.hpp"
#include "HexagonExecution.hpp"
namespace MNN {

class HexagonRuntime;

// Packs a raw W4 bank into the HMX int4 layout (weight plane followed by the
// fp16 block scales). Shared with IndexedLinear, where every expert owns one
// such bank.
bool HexagonReorderInt4WeightForVrmpyGemv(uint8_t* dst, size_t dstBytes, const uint8_t* rawInt4Data,
                                          const float* rawAlphaData, int ic, int oc, int nblk, bool asymmetric,
                                          const HexagonRuntime* runtime = nullptr);
class HexagonConvolution : public HexagonExecution {
public:
    struct Resource {
        MemChunk weight;
        // Dense-K (kernelX*kernelY*ic, zero-padded to 32) HMX weight for the small-ic fp16 path
        // that reads the NCHW upload staging directly; built when caps allow, gated per-tensor.
        MemChunk denseWeight;
        MemChunk bias;
        bool hasBias = false;
        // Optional INT4 (W4A16) packed weight buffer (my_block_q4_0 sequence)
        MemChunk int4Weight;
        // Row-major INT4 + fp16 scale copy for GatherV2 clones.
        MemChunk gatherInt4Weight;
        // Optional vrmpy-packed INT4 weight + fp32 block scales for the v81+ M=1
        // decode GEMV integer path; see matmul_q4block_gemv_i8.c.
        MemChunk gemvI8Weight;
        bool useGemvI8 = false;
        // fp32 block scales for the M=1 dynamic W8A8 GEMV path. Set
        // MNN_HEXAGON_W8A16_GEMV_I8=0 to disable it; see matmul_w8a16_gemv_i8.c.
        MemChunk gemvW8Scale;
        bool useGemvW8a16 = false;
        // Flag and metadata for INT4 path
        bool useInt4W4A16 = false;
        int int4WeightType = 0;  // ggml_type, e.g. GGML_TYPE_Q4_0
        int int4LayoutType = 0;  // 1: per-tile permuted
        int int4ScaleBlockNum = 1;
        bool int4ScaleAsymmetric = false;
        MemChunk int8Weight;
        bool useInt8W8A16 = false;
        int int8ScaleBlockNum = 1;
        bool int8ScaleAsymmetric = false;
        int gatherInputChannels = 0;
        int gatherOutputChannels = 0;
        BufferAllocator* allocator;
        ~ Resource();
    };
    virtual ~HexagonConvolution() = default;

    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;
    static std::shared_ptr<Resource> makeResource(Backend* backend, const Op* op);
    static HexagonConvolution* create(Backend *backend, const Op* op);
private:
    // FusedLinear builds its members from resources it keeps for the fused decode launch.
    friend class HexagonFusedLinear;
    ErrorCode onBuildCmd(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs,
                         std::vector<HexagonCommand>& dst) override;
    HexagonConvolution(Backend *backend, std::shared_ptr<Resource> res, const Op* op);
    std::shared_ptr<Resource> mResource;
    ConvolutionCommon::Im2ColParameter mParam;
    int mMp = 1;
    int mNp = 1;
    int mKp = 1;
    bool mUseIm2Col = false;
    bool mDenseK = false;
    std::pair<int, int> mDenseStaging = {-1, 0};
    int mKernelY = 1;
    int mKernelX = 1;
    int mStrideY = 1;
    int mStrideX = 1;
    int mDilateY = 1;
    int mDilateX = 1;
    int mRelu = 0;
    int mRelu6 = 0;
    const Op* mOp = nullptr;
    std::shared_ptr<Tensor> mTempInTensor;
    std::shared_ptr<Tensor> mTempOutTensor;
};
};

#endif
