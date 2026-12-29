//
//  ConvolutionCommon.hpp
//  MNN
//
//  Created by MNN on 2020/03/02.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef ConvolutionCommon_hpp
#define ConvolutionCommon_hpp
#include <functional>
#include "AutoStorage.h"
#include "Execution.hpp"
#include "FileLoader.hpp"
#include "MNN_generated.h"
namespace MNN {
class MNN_PUBLIC ConvolutionCommon : public Execution {
public:
    using WeightAllocator = std::function<void*(size_t bytes, int bits)>;
    static constexpr int QUANT_FP8_E4M3 = 5;
    struct Int8Common {
        AutoStorage<int8_t> weight;
        // When present, alpha takes precedence over alphaHalf because it may include fp32 corrections.
        AutoStorage<float> alpha;
        AutoStorage<int16_t> alphaHalf;
        AutoStorage<float> weightFloat;
        const IDSTQuan* quan;
        bool asymmetric;
        bool alphaIsFp16 = false;
        std::vector<int8_t> weightMap;
        bool canUseInt4 = false;
        bool canUseInt3 = false;
        bool canUseInt2 = false;
        Backend* backend = nullptr;
        int originBits = 8;
        int alphaSize;
        // Lazy accessors. Element count is alphaSize.
        const float* getAlphaFloat();
        const int16_t* getAlphaHalf();
    };
    static std::shared_ptr<Int8Common> load(const Op* op, Backend* backend = nullptr, bool forceFloat = false,
                                          bool forceInt8 = false, void* weightPtr = nullptr, bool allowFp16Alpha = false);
    static std::shared_ptr<Int8Common> load(const Op* op, Backend* backend, bool forceFloat,
                                          bool forceInt8, void* weightPtr, bool allowFp16Alpha,
                                          const WeightAllocator& allocWeight);
#ifdef MNN_EXPERT_STREAMING
    // Decode one IDST weight blob for a caller that bounds what the loader may read. The returned buffer
    // is aligned memory owned by the caller.
    static int8_t* decodeQuantWeight(BaseLoader* loader, size_t* length, Int8Common* result, bool shapeInt32,
                                     bool forceFloat, void* outputPtr, bool* outOfMemory);
    // Sizes a blob from its leading bytes before anything is allocated from the header: the decoder then
    // reads exactly headBytes + indexBytes for count elements. storageBits, when wanted, is the width the
    // decoded indexes end up with; 0 marks the W2/W3 tables.
    static bool measureQuantWeight(const uint8_t* head, size_t bytes, int64_t count, bool shapeInt32,
                                   int64_t& headBytes, int64_t& indexBytes, int* storageBits = nullptr);
    // Largest IDST blob header, including 32 dimensions and the sample table.
    static const int kQuantHeadLimit = 1 + 32 * 4 + 1 + 256;
#endif

    // Folds the model's asymmetric range minimum and extra scale into freshly decoded alpha; the
    // asymmetric flag must already be set on result.
    static void applyQuantMetadata(Int8Common* result, float minimum, float quantScale, bool legacyInt8);
    // if can not get quant bits, return 0
    static int getQuantBitFromExternalFile(const Op* op);
    static void getConvParameters(std::shared_ptr<ConvolutionCommon::Int8Common>* quanCommon, Backend* backend,
                                  const MNN::Op* op, const float** originWeight, int* originWeightSize);
    static bool getConvInt8Parameters(const MNN::Op* op, std::shared_ptr<Int8Common>& quanCommon, Backend* backend,
                                      const int8_t*& weight, int& weightSize, float* scale, int32_t* bias, int ocUpHp);

    // Return padX, padY
    static std::pair<int, int> convolutionPad(const Tensor* input, const Tensor* output,
                                              const Convolution2DCommon* common);
    // Return padLeft, padTop, padRight, padBottom
    static std::tuple<int, int, int, int> convolutionPadFull(const Tensor* input, const Tensor* output,
                                              const Convolution2DCommon* common);
    static std::pair<int, int> convolutionTransposePad(const Tensor* input, const Tensor* output,
                                                       const Convolution2DCommon* common);
    struct Im2ColParameter {
        int32_t padX;
        int32_t padY;
        int32_t dilateX;
        int32_t dilateY;
        int32_t strideX;
        int32_t strideY;
        int32_t kernelX;
        int32_t kernelY;
        int32_t icDiv4;
        int32_t kernelCountUnit;
        int32_t iw;
        int32_t ih;
        int32_t ow;
        int32_t oh;
        int32_t srcZStep;
        int32_t srcYStep;
        int32_t packCUnit;
        int32_t destICStride;
        int32_t ic; // ic packed by LP, used by im2col dst data.
        int32_t icup4; // ic packed by LP, used by im2col src data.
        int32_t srcZeroInsert2 = 0; // Hexagon-only: stride-2 deconv as conv over a 2x zero-inserted view.
        int32_t denseKSmallIc = 0;  // Hexagon-only: small-ic conv over dense-K NCHW staging; see dsp/ops.h.
    };
};
} // namespace MNN
#endif
