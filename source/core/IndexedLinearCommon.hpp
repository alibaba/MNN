//
//  IndexedLinearCommon.hpp
//  MNN
//
//  Created by MNN on 2026/09/29.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef IndexedLinearCommon_hpp
#define IndexedLinearCommon_hpp

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "core/ConvolutionCommon.hpp"
#include "core/Execution.hpp"
#include <memory>
#include <string>
#include <vector>

namespace MNN {

class FileLoader;
class Backend;

// Decode the existing weight format without introducing child executions.
class MNN_PUBLIC IndexedLinearCommon {
public:
    static bool dimensions(const Op* op, int& experts, int& inputChannels, int& outputChannels);
    // dimensions returns the physical projection width (2D for fused SwiGLU). Fused banks are
    // interleaved gate/up rows; W4 weights stay packed (high nibble first, value = nibble - 8).
    // The returned quan pointer belongs to op.
    static std::shared_ptr<ConvolutionCommon::Int8Common> loadLinear(const Op* op, int expert, Backend* backend,
                                                                     bool forceFloat = false);
    static bool loadBias(const Op* op, int expert, std::vector<float>& bias);

#ifdef MNN_EXPERT_STREAMING
    struct ExpertBankSource {
        struct Projection {
            int64_t offset = 0;
            int64_t weightBytes = 0;
            int64_t alphaBytes = 0;
            int64_t biasBytes = 0;
            const float* inlineBias = nullptr;
            bool alphaIsFp16 = false;
            bool asymmetric = false;
            bool shapeInt32 = false;
            float minimum = 0.0f;
            float quantScale = 1.0f;
        };
        std::string name;
        int inputChannels = 0;
        int outputChannels = 0;
        bool fuseSwiGLU = false;
        std::vector<Projection> projections;
    };

    // Only synchronous conversion borrows inline bias. The source Op must outlive the conversion.
    static ErrorCode buildExpertBankSource(const Op* op, ExpertBankSource& desc, int64_t sourceSize = -1);
    // The caller owns the seek cursor. Concurrent conversions must use separate loaders.
    static ErrorCode readOneProjection(FileLoader& file, const ExpertBankSource& desc, int expert,
                                       std::shared_ptr<ConvolutionCommon::Int8Common>& weight, std::vector<float>& bias);

    struct BankLayout {
        int bits = 0;
        int blockCount = 0;
        int blockSize = 0;
    };
    static ErrorCode inspectExpertBankLayout(FileLoader& file, const ExpertBankSource& desc, BankLayout& layout);
#endif
};

#if defined(MNN_EXPERT_STREAMING) && !defined(_WIN32)
// FNV-1a over the source segments, tying a record set to one weight file layout.
MNN_PUBLIC uint64_t packedSegmentsHash(const IndexedLinearCommon::ExpertBankSource& desc);
#endif


} // namespace MNN
#endif // MNN_SUPPORT_TRANSFORMER_FUSE
#endif
