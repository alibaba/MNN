//
//  diskembedding.hpp
//
//  Created by MNN on 2025/04/08.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef DISKEMBEDDING_hpp
#define DISKEMBEDDING_hpp

#include "llmconfig.hpp"
#include "core/FileLoader.hpp"

namespace MNN {
namespace Transformer {

typedef void (*DequantFunction)(const uint8_t*, float*, float, float, int);

class DiskEmbedding {
public:
    explicit DiskEmbedding(const std::shared_ptr<LlmConfig>& config, std::string fileName = "", int hiddenSize = 0, std::vector<int64_t> quant_info = {});
    ~DiskEmbedding() {}
    bool valid() const { return mSource.valid() && (mSource.data || (mFile && mFile->valid())); }
    void embedding(const std::vector<int>& input_ids, float* ptr);

private:
    void seek_read(uint8_t* dst, size_t size, size_t offset);
    const float* readAlpha(size_t token);
    std::unique_ptr<float[]> mAlpha = nullptr;
    std::vector<uint16_t> mAlphaHalf;
    size_t mAlphaRowElems = 0;
    int64_t mAlphaOffset = 0;
    bool mAlphaFp16 = false;
    std::unique_ptr<uint8_t[]> mWeight = nullptr;
    std::unique_ptr<FileLoader> mFile;
    LlmResources::Resource mSource;
    DequantFunction mDequantFunc;
    size_t mHiddenSize, mTokenSize;
    float mOffset = 0.0f;
    bool mAsymc = true;
    int64_t mWeightOffset = 0;
    int64_t mBlockNum = 0, mQuantBlock = 0, mQuantBit = 0;
};

}
}
#endif // DISKEMBEDDING_hpp
