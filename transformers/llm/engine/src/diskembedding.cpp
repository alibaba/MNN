//
//  diskembedding.cpp
//
//  Created by MNN on 2025/04/08.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <climits>
#include <cstring>
#include <limits>
#include <memory>
#include <unordered_map>
#include "diskembedding.hpp"
#include "half.hpp"

namespace MNN {
namespace Transformer {

static void q41_dequant_ref(const uint8_t* src, float* dst, float scale, float zero, int size) {
    for (int i = 0; i < size / 2; i++) {
        int x          = src[i];
        int x1         = x / 16;
        int x2         = x % 16;
        float w1       = x1 * scale + zero;
        float w2       = x2 * scale + zero;
        dst[2 * i]     = w1;
        dst[2 * i + 1] = w2;
    }
}

static void q81_dequant_ref(const uint8_t* src, float* dst, float scale, float zero, int size) {
    for (int i = 0; i < size; i++) {
        dst[i] = (src[i]) * scale + zero;
    }
}

static void q21_dequant_ref(const uint8_t* src, float* dst, float scale, float zero, int size) {
    for (int i = 0; i < size / 4; i++) {
        int x = src[i];
        dst[4 * i]     = ((x >> 6) & 3) * scale + zero;
        dst[4 * i + 1] = ((x >> 4) & 3) * scale + zero;
        dst[4 * i + 2] = ((x >> 2) & 3) * scale + zero;
        dst[4 * i + 3] = (x & 3) * scale + zero;
    }
}

static void q31_dequant_ref(const uint8_t* src, float* dst, float scale, float zero, int size) {
    // 3-bit MSB-first bit-packed (mirrors SplitBufToArray): value i at bit offset 3*i.
    int bitpos = 0;
    for (int i = 0; i < size; i++) {
        int r = bitpos % 8;
        int shift = 8 - 3 - r;
        int v;
        if (shift < 0) {
            v = ((src[bitpos / 8] << (-shift)) | (src[bitpos / 8 + 1] >> (8 + shift))) & 7;
        } else {
            v = (src[bitpos / 8] >> shift) & 7;
        }
        dst[i] = v * scale + zero;
        bitpos += 3;
    }
}

static float readAlphaValue(const uint8_t* src, size_t elemBytes) {
    if (elemBytes == sizeof(uint16_t)) {
        uint16_t raw;
        memcpy(&raw, src, sizeof(raw));
        half_float::half value;
        memcpy(&value, &raw, sizeof(value));
        return float(value);
    }
    float value;
    memcpy(&value, src, sizeof(value));
    return value;
}

static bool checkedAdd(size_t a, size_t b, size_t* result) {
    if (a > std::numeric_limits<size_t>::max() - b) {
        return false;
    }
    *result = a + b;
    return true;
}

static bool checkedMul(size_t a, size_t b, size_t* result) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    *result = a * b;
    return true;
}

static bool toSize(int64_t value, size_t* result) {
    if (value < 0 || static_cast<uint64_t>(value) > std::numeric_limits<size_t>::max()) {
        return false;
    }
    *result = static_cast<size_t>(value);
    return true;
}

DiskEmbedding::~DiskEmbedding() {
    if (mMapped) {
        MNNUnmapFile(const_cast<uint8_t*>(mBaseData), mBaseSize);
    }
}

bool DiskEmbedding::openSourceFile(const std::shared_ptr<LlmConfig>& config, const std::string& fileName,
                                   bool useMmap, const std::string& directLocator) {
    if (!directLocator.empty()) {
        mSource = LlmResources::Resource();
        mSource.path = directLocator;
        useMmap = false;
    } else {
        mSource = config->resource(fileName);
    }
    if (!mSource.valid()) {
        return false;
    }
    if (mSource.data != nullptr) {
        // Memory-backed resource: read in place, never map it.
        if (mSource.size == 0 || mSource.size > std::numeric_limits<size_t>::max()) {
            return false;
        }
        mBaseData = mSource.data;
        mBaseSize = static_cast<size_t>(mSource.size);
        mSourceSize = mBaseSize;
        return true;
    }
    const std::string path = mSource.filePath();
    if (path.empty()) {
        return false;
    }
    if (useMmap && !mSource.bounded && !FileLoader::isFileRegion(path)) {
        // The mapped file must stay immutable while it backs embedding reads.
        file_t file = MNNOpenFile(path.c_str(), MNN_FILE_READ);
        if (file != INVALID_FILE) {
            const size_t fileSize = MNNGetFileSize(file);
            if (fileSize > 0) {
                mBaseData = reinterpret_cast<const uint8_t*>(MNNMmapFile(file, fileSize, true));
                if (mBaseData != nullptr) {
                    mBaseSize = fileSize;
                    mSourceSize = fileSize;
                    mMapped = true;
                }
            }
            MNNCloseFile(file);
            if (mMapped) {
                return true;
            }
        }
    }
    mFile.reset(new FileLoader(path.c_str(), true));
    if (mFile == nullptr || !mFile->valid()) {
        return false;
    }
    const int64_t fileSize = mFile->contentSize();
    if (!toSize(fileSize, &mSourceSize) || mSourceSize == 0) {
        return false;
    }
    return true;
}

bool DiskEmbedding::readBytes(uint8_t* dst, size_t size, size_t offset) const {
    const size_t limit = mBaseData != nullptr ? mBaseSize : std::numeric_limits<size_t>::max();
    if (offset > limit) {
        return false;
    }
    if (size > limit - offset) {
        return false;
    }
    if (mBaseData != nullptr) {
        memcpy(dst, mBaseData + offset, size);
        return true;
    }
    if (mFile == nullptr || mFile->offset(offset) != 0) {
        return false;
    }
    return mFile->read(reinterpret_cast<char*>(dst), size);
}

const uint8_t* DiskEmbedding::readToken(size_t token) {
    if (token >= mTokenCount || mTokenSize == 0) {
        return nullptr;
    }
    size_t tokenOffset = 0;
    size_t offset = 0;
    if (!checkedMul(token, mTokenSize, &tokenOffset) || !checkedAdd(mWeightOffset, tokenOffset, &offset)) {
        return nullptr;
    }
    if (mBaseData != nullptr) {
        size_t end = 0;
        if (!checkedAdd(offset, mTokenSize, &end) || end > mBaseSize) {
            return nullptr;
        }
        return mBaseData + offset;
    }
    if (mFile->offset(offset) != 0 || !mFile->read(reinterpret_cast<char*>(mWeight.get()), mTokenSize)) {
        return nullptr;
    }
    return mWeight.get();
}

const uint8_t* DiskEmbedding::readTokenAlpha(size_t token) {
    if (token >= mTokenCount || mAlphaTokenBytes == 0) {
        return nullptr;
    }
    size_t tokenOffset = 0;
    size_t tokenEnd = 0;
    size_t offset = 0;
    if (!checkedMul(token, mAlphaTokenBytes, &tokenOffset) ||
        !checkedAdd(tokenOffset, mAlphaTokenBytes, &tokenEnd) || tokenEnd > mAlphaDiskSize ||
        !checkedAdd(mAlphaOffset, tokenOffset, &offset)) {
        return nullptr;
    }
    if (mBaseData != nullptr) {
        size_t end = 0;
        if (!checkedAdd(offset, mAlphaTokenBytes, &end) || end > mBaseSize) {
            return nullptr;
        }
        return mBaseData + offset;
    }
    if (!readBytes(mAlpha.get(), mAlphaTokenBytes, offset)) {
        return nullptr;
    }
    return mAlpha.get();
}

DiskEmbedding::DiskEmbedding(const std::shared_ptr<LlmConfig>& config, std::string fileName, int hiddenSize,
                             std::vector<int64_t> quant_info, const std::string& tiedLocator) {
    // External positional list (e.g. ple_quant) takes precedence; otherwise read structured form from config.
    LlmConfig::TieEmbeddingsInfo info =
        quant_info.size() >= 5 ? LlmConfig::parseTieEmbeddings(quant_info) : config->tie_embeddings_info();
    const int resolvedHiddenSize = hiddenSize > 0 ? hiddenSize : config->hidden_size();
    if (resolvedHiddenSize <= 0) {
        MNN_ERROR("Invalid embedding hidden size\n");
        return;
    }
    mHiddenSize = static_cast<size_t>(resolvedHiddenSize);
    if (mHiddenSize > std::numeric_limits<size_t>::max() / sizeof(float)) {
        MNN_ERROR("Embedding hidden size is too large\n");
        return;
    }
    if (hiddenSize > 0 && !fileName.empty() && quant_info.empty()) {
        // PLE bf16 path
        if (!checkedMul(mHiddenSize, sizeof(int16_t), &mTokenSize)) {
            MNN_ERROR("Invalid embedding token size\n");
            return;
        }
        if (!openSourceFile(config, fileName, config->use_mmap())) {
            MNN_ERROR("Failed to open embedding file!\n");
            return;
        }
        const size_t payloadSize = mSourceSize;
        if (payloadSize == 0 || payloadSize % mTokenSize != 0) {
            MNN_ERROR("Invalid embedding file size\n");
            return;
        }
        mTokenCount = payloadSize / mTokenSize;
    } else if (info.valid) {
        size_t weightOffset = 0;
        size_t alphaOffset = 0;
        size_t alphaSize = 0;
        size_t quantBit = 0;
        if (!toSize(info.weight_offset, &weightOffset) || !toSize(info.alpha_offset, &alphaOffset) ||
            !toSize(info.alpha_size, &alphaSize) || !toSize(info.quant_bit, &quantBit) ||
            (quantBit != 8 && quantBit != 4 && quantBit != 3 && quantBit != 2 && quantBit != 16) ||
            alphaOffset < weightOffset) {
            MNN_ERROR("Invalid embedding quantization metadata\n");
            return;
        }
        mWeightOffset = weightOffset;
        mQuantBit = quantBit;
        mAlphaOffset = alphaOffset;
        mAlphaDiskSize = alphaSize;
        const bool alphaIsFp16 = info.alpha_fp16;
        if (mWeightOffset == 0) {
            // embedding_int8/4.bin
            if (fileName.empty()) {
                fileName = config->embedding_file();
            }
        } else {
            fileName = config->llm_weight();
        }
        const std::string& directLocator = (mWeightOffset != 0 && !tiedLocator.empty()) ? tiedLocator : std::string();
        if (!openSourceFile(config, fileName, config->use_mmap(), directLocator)) {
            MNN_ERROR("Failed to open embedding resource: %s\n", fileName.c_str());
            return;
        }
        size_t tokenBits = 0;
        if (!checkedMul(mHiddenSize, mQuantBit, &tokenBits) || tokenBits % 8 != 0) {
            MNN_ERROR("Invalid embedding token size\n");
            return;
        }
        mTokenSize = tokenBits / 8;
        if (mTokenSize == 0 || mAlphaOffset > mSourceSize) {
            MNN_ERROR("Invalid embedding file size\n");
            return;
        }
        const size_t weightBytes = mAlphaOffset - mWeightOffset;
        if (weightBytes == 0 || weightBytes % mTokenSize != 0) {
            MNN_ERROR("Invalid embedding weight size\n");
            return;
        }
        mTokenCount = weightBytes / mTokenSize;
        size_t alphaEnd = 0;
        if (!checkedAdd(mAlphaOffset, mAlphaDiskSize, &alphaEnd) || alphaEnd > mSourceSize) {
            MNN_ERROR("Embedding alpha is outside the source file\n");
            return;
        }
        if (mQuantBit != 16) {
            size_t quantBlock = 0;
            if (!toSize(info.quant_block, &quantBlock)) {
                MNN_ERROR("Invalid embedding quantization metadata\n");
                return;
            }
            if (quantBlock == 0) {
                mBlockNum = 1;
                mQuantBlock = mHiddenSize; // be used for mDequantFunc.
            } else {
                mQuantBlock = quantBlock;
                if (mQuantBlock > mHiddenSize || mHiddenSize % mQuantBlock != 0) {
                    MNN_ERROR("Invalid embedding quant block\n");
                    return;
                }
                mBlockNum = mHiddenSize / mQuantBlock;
            }
            if (mQuantBlock > INT_MAX || mBlockNum == 0) {
                MNN_ERROR("Embedding quant block is too large\n");
                return;
            }
            size_t blockBits = 0;
            if (!checkedMul(mQuantBlock, mQuantBit, &blockBits) || blockBits % 8 != 0) {
                MNN_ERROR("Invalid embedding quant block\n");
                return;
            }
            if (mQuantBit == 8) {
                mDequantFunc = q81_dequant_ref;
            } else if (mQuantBit == 4) {
                mDequantFunc = q41_dequant_ref;
            } else if (mQuantBit == 3) {
                mDequantFunc = q31_dequant_ref;
            } else {
                mDequantFunc = q21_dequant_ref;
            }
            mAlphaElemBytes = alphaIsFp16 ? sizeof(uint16_t) : sizeof(float);
            if (mAlphaDiskSize % mAlphaElemBytes != 0) {
                MNN_ERROR("Invalid embedding quantization metadata\n");
                return;
            }
            const size_t alphaElems = mAlphaDiskSize / mAlphaElemBytes;
            size_t alphaValues = 0;
            size_t doubleAlphaValues = 0;
            if (!checkedMul(mBlockNum, mTokenCount, &alphaValues) || !checkedMul(alphaValues, 2, &doubleAlphaValues)) {
                MNN_ERROR("Invalid embedding alpha size\n");
                return;
            }
            if (alphaElems == alphaValues) {
                mAsymc = false;
            } else if (alphaElems == doubleAlphaValues) {
                mAsymc = true;
            } else {
                MNN_ERROR("Invalid embedding alpha size\n");
                return;
            }
            size_t valuesPerToken = 0;
            if (!checkedMul(mBlockNum, mAsymc ? 2 : 1, &valuesPerToken) ||
                !checkedMul(valuesPerToken, mAlphaElemBytes, &mAlphaTokenBytes) || mAlphaTokenBytes == 0) {
                MNN_ERROR("Invalid embedding alpha size\n");
                return;
            }
            mOffset = -(1 << (mQuantBit - 1));
            // Read per-token alpha on demand in embedding() rather than eagerly decoding the
            // full vocab's alpha table into RAM at load time.
            if (mBaseData == nullptr) {
                mAlpha.reset(new uint8_t[mAlphaTokenBytes]);
            }
        } else if (mAlphaDiskSize != 0) {
            MNN_ERROR("FP16 embedding must not have alpha data\n");
            return;
        }
    } else {
        if (fileName.empty()) {
            fileName = config->embedding_file();
        }
        if (!checkedMul(mHiddenSize, sizeof(int16_t), &mTokenSize)) {
            MNN_ERROR("Invalid embedding token size\n");
            return;
        }
        if (!openSourceFile(config, fileName, config->use_mmap())) {
            MNN_ERROR("Failed to open embedding file!\n");
            return;
        }
        if (mSourceSize == 0 || mSourceSize % mTokenSize != 0) {
            MNN_ERROR("Invalid embedding file size\n");
            return;
        }
        mTokenCount = mSourceSize / mTokenSize;
    }
    if (mBaseData == nullptr) {
        mWeight.reset(new uint8_t[mTokenSize]);
    }
    mValid = true;
}

bool DiskEmbedding::embedding(const std::vector<int>& input_ids, float* dst) {
    if (dst == nullptr || !mValid) {
        return false;
    }
    size_t outputSize = 0;
    if (!checkedMul(input_ids.size(), mHiddenSize, &outputSize) ||
        !checkedMul(outputSize, sizeof(float), &outputSize)) {
        return false;
    }
    for (int id : input_ids) {
        if (id < 0 || static_cast<size_t>(id) >= mTokenCount) {
            MNN_ERROR("Invalid embedding token: %d, token count: %zu\n", id, mTokenCount);
            return false;
        }
    }
    std::unordered_map<int, size_t> cache_tokens;
    cache_tokens.reserve(input_ids.size());
#define TRY_CACHE_TOKEN                                                                        \
    if (cache_tokens.find(token) != cache_tokens.end()) {                                      \
        size_t index = cache_tokens[token];                                                    \
        memcpy(dst + i * mHiddenSize, dst + index * mHiddenSize, mHiddenSize * sizeof(float)); \
        continue;                                                                              \
    } else {                                                                                   \
        cache_tokens.insert(std::make_pair(token, i));                                         \
    }

    if (mDequantFunc != nullptr) {
        // quant
        if (mAsymc) {
            for (size_t i = 0; i < input_ids.size(); i++) {
                const int tokenId = input_ids[i];
                size_t token = static_cast<size_t>(tokenId);
                TRY_CACHE_TOKEN;
                auto src = readToken(token);
                if (src == nullptr) {
                    MNN_ERROR("Invalid embedding token: %zu\n", token);
                    return false;
                }
                auto alphaRaw = readTokenAlpha(token);
                if (alphaRaw == nullptr) {
                    MNN_ERROR("Invalid embedding alpha for token: %zu\n", token);
                    return false;
                }
                auto dptr = dst + i * mHiddenSize;
                for (size_t n = 0; n < mBlockNum; n++) {
                    auto dst_ptr = dptr + n * mQuantBlock;
                    auto src_ptr = src + n * (mQuantBlock * mQuantBit / 8);
                    const auto blockAlpha = alphaRaw + n * 2 * mAlphaElemBytes;
                    float min_val = readAlphaValue(blockAlpha, mAlphaElemBytes);
                    float scale = readAlphaValue(blockAlpha + mAlphaElemBytes, mAlphaElemBytes);
                    float zero = min_val + scale * mOffset;
                    mDequantFunc(src_ptr, dst_ptr, scale, zero, static_cast<int>(mQuantBlock));
                }
            }
        } else {
            for (size_t i = 0; i < input_ids.size(); i++) {
                const int tokenId = input_ids[i];
                size_t token = static_cast<size_t>(tokenId);
                TRY_CACHE_TOKEN;
                auto src = readToken(token);
                if (src == nullptr) {
                    MNN_ERROR("Invalid embedding token: %zu\n", token);
                    return false;
                }
                auto alphaRaw = readTokenAlpha(token);
                if (alphaRaw == nullptr) {
                    MNN_ERROR("Invalid embedding alpha for token: %zu\n", token);
                    return false;
                }
                auto dptr = dst + i * mHiddenSize;
                for (size_t n = 0; n < mBlockNum; n++) {
                    auto dst_ptr = dptr + n * mQuantBlock;
                    auto src_ptr = src + n * (mQuantBlock * mQuantBit / 8);
                    float scale = readAlphaValue(alphaRaw + n * mAlphaElemBytes, mAlphaElemBytes);
                    float zero = mOffset * scale;
                    mDequantFunc(src_ptr, dst_ptr, scale, zero, static_cast<int>(mQuantBlock));
                }
            }
        }
        return true;
    }
    if (mQuantBit == 16) {
        // FP16
        for (size_t i = 0; i < input_ids.size(); i++) {
            const int tokenId = input_ids[i];
            size_t token = static_cast<size_t>(tokenId);
            TRY_CACHE_TOKEN;
            auto src = readToken(token);
            if (src == nullptr) {
                MNN_ERROR("Invalid embedding token: %zu\n", token);
                return false;
            }
            auto srcPtr = reinterpret_cast<const half_float::half*>(src);
            auto dst_ptr = reinterpret_cast<float*>(dst + i * mHiddenSize);
            for (size_t j = 0; j < mHiddenSize; j++) {
                dst_ptr[j] = srcPtr[j];
            }
        }
        return true;
    }
    // bf16
    for (size_t i = 0; i < input_ids.size(); i++) {
        const int tokenId = input_ids[i];
        size_t token = static_cast<size_t>(tokenId);
        TRY_CACHE_TOKEN;
        auto src = readToken(token);
        if (src == nullptr) {
            MNN_ERROR("Invalid embedding token: %zu\n", token);
            return false;
        }
        const auto srcPtr = reinterpret_cast<const uint16_t*>(src);
        auto dst_ptr = dst + i * mHiddenSize;
        for (size_t j = 0; j < mHiddenSize; ++j) {
            const uint32_t bits = uint32_t(srcPtr[j]) << 16;
            memcpy(dst_ptr + j, &bits, sizeof(bits));
        }
    }
#undef TRY_CACHE_TOKEN
    return true;
}

void NgramEmbedding::Rows::read(uint8_t* dst, size_t bytes, uint64_t offset) {
    if (data) {
        if (offset <= size && bytes <= size - offset) {
            ::memcpy(dst, data + offset, bytes);
        } else {
            ::memset(dst, 0, bytes);
        }
        return;
    }
    file->offset(offset);
    file->read((char*)dst, bytes);
}

NgramEmbedding::Rows NgramEmbedding::open(const LlmResources::Resource& resource) {
    Rows rows;
    rows.data = resource.data;
    if (rows.data) {
        rows.data += resource.offset;
        rows.size = resource.size >= resource.offset ? resource.size - resource.offset : 0;
        return rows;
    }
    rows.file.reset(new FileLoader(resource.filePath().c_str(), true));
    rows.size = rows.file->valid() ? rows.file->size() : 0;
    return rows;
}

NgramEmbedding::NgramEmbedding(const std::shared_ptr<LlmConfig>& config) : mConfig(config) {
    auto info = config->config_["ple_ngram"];
    if (!info.is_object()) {
        return;
    }
    mEosTokenId = info.value("eos_token_id", 0);
    mNgramSize = info.value("ngram_size", 0);
    mHeadsPerNgram = info.value("heads_per_ngram", 0);
    mEmbedDim = info.value("embed_dim", 0);
    mMultipliers = info.value("multipliers", std::vector<int64_t>{});
    mVocabSizes = info.value("vocab_sizes", std::vector<int64_t>{});
    mOffsets = info.value("offsets", std::vector<int64_t>{});
    mQuantBit = info.value("quant_bit", 0);
    mQuantBlock = info.value("quant_block", 0);
    mSymmetric = info.value("symmetric", false);
    if (mNgramSize <= 0 || mHeadsPerNgram <= 0 || mEmbedDim <= 0 || mQuantBit <= 0 ||
        mMultipliers.size() != (size_t)mNgramSize || mVocabSizes.empty() || mVocabSizes.size() != mOffsets.size() ||
        mEmbedDim % (int)mVocabSizes.size() != 0) {
        MNN_ERROR("[LLM] Invalid ple_ngram config\n");
        return;
    }
    // Alpha rows are quantized per head row (width = embed_dim / heads), matching the
    // exporter where one quantized table row is one head's slice. Mirror torch_utils'
    // block-size halving so the runtime block grid matches the on-disk alpha layout.
    const int width = mEmbedDim / (int)mVocabSizes.size();
    if (mQuantBlock <= 0) {
        mQuantBlock = width;
    }
    while (width % mQuantBlock != 0) {
        mQuantBlock /= 2;
    }
    mBlocks = width / mQuantBlock;
    mWeight = open(config->resource(config->modelFile(info.value("weight_file", ""))));
    if (mQuantBit < 16) {
        mAlpha = open(config->resource(config->modelFile(info.value("alpha_file", ""))));
    }
    if (!valid()) {
        MNN_ERROR("[LLM] Failed to open PLE n-gram table\n");
    }
}

int64_t NgramEmbedding::rowOf(const int64_t* tokens, int head) const {
    // tokens[] is oldest-first: the current token sits at tokens[mNgramSize - 1] and
    // tokens[mNgramSize - 1 - k] is the token k steps back. The hash of an order-n
    // n-gram applies multiplier[0] to the current token and multiplier[k] to the
    // token k steps back, combining the newest n terms.
    const int current = mNgramSize - 1;
    int terms = 2 + head / mHeadsPerNgram;
    int64_t mixed = tokens[current] * mMultipliers[0];
    for (int position = 1; position < terms; ++position) {
        mixed ^= tokens[current - position] * mMultipliers[position];
    }
    int64_t row = mixed % mVocabSizes[head];
    if (row < 0) {
        row += mVocabSizes[head];
    }
    return row + mOffsets[head];
}

void NgramEmbedding::embedding(const std::vector<int>& history, const std::vector<int>& input_ids, float* dst) {
    const int context = mNgramSize - 1;
    const int heads = (int)mVocabSizes.size();
    const int width = mEmbedDim / heads;
    const size_t rowBytes = (size_t)width * mQuantBit / 8;
    const size_t alphaBytes = (mQuantBit < 16) ? mBlocks * (mSymmetric ? 1 : 2) * sizeof(float) : 0;
    std::vector<int64_t> tokens(context + 1);
    mRow.resize(rowBytes);
    if (alphaBytes) {
        mAlphaRow.resize(alphaBytes);
    }
    for (size_t t = 0; t < input_ids.size(); ++t) {
        // tokens[i] is the token `context - i` positions before the current one, taken from
        // history + input_ids; one that would reach across an eos belongs to an older segment.
        for (int i = 0; i <= context; ++i) {
            long index = (long)history.size() + (long)t - (context - i);
            int64_t token = mEosTokenId;
            if (index >= (long)history.size()) {
                token = input_ids[index - history.size()];
            } else if (index >= 0) {
                token = history[index];
            }
            tokens[i] = token;
        }
        for (int i = 0; i < context; ++i) {
            for (int k = i; k < context; ++k) {
                if (tokens[k] == mEosTokenId) {
                    tokens[i] = mEosTokenId;
                }
            }
        }
        for (int head = 0; head < heads; ++head) {
            float* out = dst + t * mEmbedDim + head * width;
            const int64_t row = rowOf(tokens.data(), head);
            mWeight.read(mRow.data(), rowBytes, (uint64_t)row * rowBytes);
            if (mQuantBit == 16) {
                const auto src = reinterpret_cast<const half_float::half*>(mRow.data());
                for (int i = 0; i < width; ++i) {
                    out[i] = float(src[i]);
                }
                continue;
            }
            mAlpha.read(mAlphaRow.data(), alphaBytes, (uint64_t)row * alphaBytes);
            const float* alpha = reinterpret_cast<const float*>(mAlphaRow.data());
            for (int i = 0; i < width; ++i) {
                const int block = mQuantBlock > 0 ? i / mQuantBlock : 0;
                float scale, zero;
                if (mSymmetric) {
                    scale = alpha[block];
                    zero = scale * -(1 << (mQuantBit - 1));
                } else {
                    // Stored as (min, scale); the exporter's convention matches embeddings_int4.bin.
                    scale = alpha[2 * block + 1];
                    zero = alpha[2 * block] + scale * -(1 << (mQuantBit - 1));
                }
                int q;
                if (mQuantBit == 4) {
                    q = (i % 2 == 0) ? mRow[i / 2] / 16 : mRow[i / 2] % 16;
                } else {
                    q = mRow[i];
                }
                out[i] = q * scale + zero;
            }
        }
    }
}

}
}
