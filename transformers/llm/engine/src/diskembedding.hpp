//
//  diskembedding.hpp
//
//  Created by MNN on 2025/04/08.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef DISKEMBEDDING_hpp
#define DISKEMBEDDING_hpp

#include <cstdint>
#include <memory>
#include <vector>
#include "llmconfig.hpp"
#include "core/FileLoader.hpp"
#include "core/MNNFileUtils.h"

namespace MNN {
namespace Transformer {

typedef void (*DequantFunction)(const uint8_t*, float*, float, float, int);

class DiskEmbedding {
public:
    explicit DiskEmbedding(const std::shared_ptr<LlmConfig>& config, std::string fileName = "", int hiddenSize = 0,
                           std::vector<int64_t> quant_info = {}, const std::string& tiedLocator = {});
    ~DiskEmbedding();
    bool embedding(const std::vector<int>& input_ids, float* ptr);
    bool valid() const { return mValid; }
    bool mapped() const { return mMapped; }

private:
    bool openSourceFile(const std::shared_ptr<LlmConfig>& config, const std::string& fileName, bool useMmap,
                        const std::string& directLocator = {});
    bool readBytes(uint8_t* dst, size_t size, size_t offset) const;
    const uint8_t* readToken(size_t token);
    const uint8_t* readTokenAlpha(size_t token);

    std::unique_ptr<uint8_t[]> mAlpha = nullptr;
    std::unique_ptr<uint8_t[]> mWeight = nullptr;
    std::unique_ptr<FileLoader> mFile;
    LlmResources::Resource mSource;
    const uint8_t* mBaseData = nullptr;
    size_t mBaseSize = 0;
    size_t mSourceSize = 0;
    size_t mAlphaOffset = 0;
    size_t mAlphaDiskSize = 0;
    size_t mAlphaElemBytes = 0;
    size_t mAlphaTokenBytes = 0;
    size_t mTokenCount = 0;
    DequantFunction mDequantFunc = nullptr;
    size_t mHiddenSize = 0, mTokenSize = 0;
    float mOffset = 0.0f;
    bool mAsymc = true;
    bool mValid = false;
    bool mMapped = false;
    size_t mWeightOffset = 0;
    size_t mBlockNum = 0, mQuantBlock = 0, mQuantBit = 0;
};

// Hashed n-gram table of the Qwen4 PLE layer; rows are read and dequantized on demand.
class NgramEmbedding {
public:
    explicit NgramEmbedding(const std::shared_ptr<LlmConfig>& config);
    bool valid() const { return mWeight.valid() && (mQuantBit == 16 || mAlpha.valid()); }
    // Fills [input_ids.size(), embedDim()] with the rows of the tokens that follow `history`
    // (older first, at most ngramSize() - 1 tokens; missing context is the eos token).
    void embedding(const std::vector<int>& history, const std::vector<int>& input_ids, float* dst);
    int ngramSize() const { return mNgramSize; }
    int embedDim() const { return mEmbedDim; }
    int eosTokenId() const { return mEosTokenId; }

private:
    struct Rows {
        const uint8_t* data = nullptr;
        uint64_t size = 0;
        std::unique_ptr<FileLoader> file;
        bool valid() const { return data || (file && file->valid()); }
        void read(uint8_t* dst, size_t bytes, uint64_t offset);
    };
    int64_t rowOf(const int64_t* tokens, int head) const;
    Rows open(const LlmResources::Resource& resource);

    std::shared_ptr<LlmConfig> mConfig;
    Rows mWeight, mAlpha;
    std::vector<int64_t> mMultipliers, mVocabSizes, mOffsets;
    int mEosTokenId = 0, mNgramSize = 0, mHeadsPerNgram = 0, mEmbedDim = 0;
    int mQuantBit = 0, mQuantBlock = 0, mBlocks = 0;
    bool mSymmetric = false;
    std::vector<uint8_t> mRow, mAlphaRow;
};

}
}
#endif // DISKEMBEDDING_hpp
