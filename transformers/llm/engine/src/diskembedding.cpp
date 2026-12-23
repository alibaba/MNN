//
//  diskembedding.cpp
//
//  Created by MNN on 2025/04/08.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <cstring>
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

void DiskEmbedding::seek_read(uint8_t* dst, size_t size, size_t offset) {
    if (mSource.data) {
        if (offset <= mSource.size && size <= mSource.size - offset) {
            memcpy(dst, mSource.data + offset, size);
        } else {
            memset(dst, 0, size);
            MNN_ERROR("Embedding read exceeds resource bounds.\n");
        }
        return;
    }
    mFile->offset(offset);
    mFile->read((char*)dst, size);
}

DiskEmbedding::DiskEmbedding(const std::shared_ptr<LlmConfig>& config, std::string fileName, int hiddenSize, std::vector<int64_t> quant_info) {
    auto open = [&](const std::string& path) {
        mSource = config->resource(path);
        if (!mSource.data) {
            mFile.reset(new FileLoader(mSource.filePath().c_str(), true));
        }
    };
    // External positional list (e.g. ple_quant) takes precedence; otherwise read structured form from config.
    LlmConfig::TieEmbeddingsInfo info =
        quant_info.size() >= 5 ? LlmConfig::parseTieEmbeddings(quant_info) : config->tie_embeddings_info();
    mHiddenSize        = hiddenSize > 0 ? hiddenSize : config->hidden_size();
    if (hiddenSize > 0 && !fileName.empty() && quant_info.empty()) {
        // PLE bf16 path
        mTokenSize = mHiddenSize * sizeof(int16_t);
        open(fileName);
    } else if (info.valid) {
        mWeightOffset = info.weight_offset;
        mQuantBit = info.quant_bit;
        mQuantBlock = info.quant_block;
        const bool alphaIsFp16 = info.alpha_fp16;
        if (mWeightOffset == 0) {
            // embedding_int8/4.bin
            if (fileName.empty()) {
                fileName = config->embedding_file();
            }
        } else {
            fileName = config->llm_weight();
        }
        open(fileName);
        if (!valid()) {
            MNN_ERROR("Failed to open embedding resource: %s\n", fileName.c_str());
            return;
        }
        mTokenSize = mHiddenSize * mQuantBit / 8;
        // TODO: optimize dequant function
        if (mQuantBit != 16) {
            if (mQuantBlock == 0) {
                mBlockNum = 1;
                mQuantBlock = mHiddenSize; // be used for mDequantFunc.
            } else {
                mBlockNum = mHiddenSize / mQuantBlock;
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
            auto a_offset = info.alpha_offset;
            auto alpha_size_disk = info.alpha_size;
            size_t oc = (a_offset - mWeightOffset) * 8 / mQuantBit / mHiddenSize;

            // Read per-token alpha on demand in embedding() rather than eagerly decoding
            // the full vocab's alpha table into RAM at load time (saves ~17 MB RAM and
            // ~10 ms per load for 152k-vocab tied embeddings).
            const size_t alphaElemBytes = alphaIsFp16 ? sizeof(uint16_t) : sizeof(float);
            const size_t alphaElems = alpha_size_disk / alphaElemBytes;
            const size_t alphaSizeFp32 = alphaElems * sizeof(float);
            mOffset = -(1 << (mQuantBit - 1));
            if (alphaSizeFp32 == sizeof(float) * mBlockNum * oc) {
                mAsymc = false;
            } else {
                MNN_ASSERT(alphaSizeFp32 == 2 * sizeof(float) * mBlockNum * oc);
                mAsymc = true;
            }
            mHasQuantAlpha = true;
            mAlphaIsFp16 = alphaIsFp16;
            mAlphaOffset = a_offset;
            mAlphaTokenBytes = static_cast<size_t>(mBlockNum) * (mAsymc ? 2 : 1) * alphaElemBytes;
            mAlpha.reset(new uint8_t[mAlphaTokenBytes]);
        }
    } else {
        if (fileName.empty()) {
            fileName = config->embedding_file();
        }
        mTokenSize = mHiddenSize * sizeof(int16_t);
        open(fileName);
    }
    if (!valid()) {
        MNN_ERROR("Failed to open embedding file!\n");
    }
    mWeight.reset(new uint8_t[mTokenSize]);
}

void DiskEmbedding::embedding(const std::vector<int>& input_ids, float* dst) {
    std::unordered_map<int, int> cache_tokens;
#define TRY_CACHE_TOKEN \
    if (cache_tokens.find(token) != cache_tokens.end()) {\
        int index = cache_tokens[token];\
        memcpy(dst + i * mHiddenSize, dst + index * mHiddenSize, mHiddenSize * sizeof(float));\
        continue;\
    } else {\
        cache_tokens.insert(std::make_pair(token, i));\
    }

    if (mHasQuantAlpha) {
        // quant
        if (mAsymc) {
            for (size_t i = 0; i < input_ids.size(); i++) {
                size_t token = input_ids[i];
                TRY_CACHE_TOKEN;
                seek_read(mWeight.get(), mTokenSize, mWeightOffset + token * mTokenSize);
                seek_read(mAlpha.get(), mAlphaTokenBytes, mAlphaOffset + token * mAlphaTokenBytes);
                auto dptr = dst + i * mHiddenSize;
                if (mAlphaIsFp16) {
                    auto alpha_ptr = reinterpret_cast<const half_float::half*>(mAlpha.get());
                    for (int n = 0; n < mBlockNum; n++) {
                        auto dst_ptr     = dptr + n * mQuantBlock;
                        uint8_t* src_ptr = mWeight.get() + n * (mQuantBlock * mQuantBit / 8);
                        float min_val    = float(alpha_ptr[n * 2]);
                        float scale      = float(alpha_ptr[n * 2 + 1]);
                        float zero       = min_val + scale * mOffset;
                        mDequantFunc(src_ptr, dst_ptr, scale, zero, mQuantBlock);
                    }
                } else {
                    auto alpha_ptr = reinterpret_cast<const float*>(mAlpha.get());
                    for (int n = 0; n < mBlockNum; n++) {
                        auto dst_ptr     = dptr + n * mQuantBlock;
                        uint8_t* src_ptr = mWeight.get() + n * (mQuantBlock * mQuantBit / 8);
                        float scale      = alpha_ptr[n * 2 + 1];
                        float zero       = alpha_ptr[n * 2] + scale * mOffset;
                        mDequantFunc(src_ptr, dst_ptr, scale, zero, mQuantBlock);
                    }
                }
            }
        } else {
            for (size_t i = 0; i < input_ids.size(); i++) {
                size_t token = input_ids[i];
                TRY_CACHE_TOKEN;
                seek_read(mWeight.get(), mTokenSize, mWeightOffset + token * mTokenSize);
                seek_read(mAlpha.get(), mAlphaTokenBytes, mAlphaOffset + token * mAlphaTokenBytes);
                auto dptr = dst + i * mHiddenSize;
                if (mAlphaIsFp16) {
                    auto alpha_ptr = reinterpret_cast<const half_float::half*>(mAlpha.get());
                    for (int n = 0; n < mBlockNum; n++) {
                        auto dst_ptr     = dptr + n * mQuantBlock;
                        uint8_t* src_ptr = mWeight.get() + n * (mQuantBlock * mQuantBit / 8);
                        float scale      = float(alpha_ptr[n]);
                        float zero       = mOffset * scale;
                        mDequantFunc(src_ptr, dst_ptr, scale, zero, mQuantBlock);
                    }
                } else {
                    auto alpha_ptr = reinterpret_cast<const float*>(mAlpha.get());
                    for (int n = 0; n < mBlockNum; n++) {
                        auto dst_ptr     = dptr + n * mQuantBlock;
                        uint8_t* src_ptr = mWeight.get() + n * (mQuantBlock * mQuantBit / 8);
                        float scale      = alpha_ptr[n];
                        float zero       = mOffset * scale;
                        mDequantFunc(src_ptr, dst_ptr, scale, zero, mQuantBlock);
                    }
                }
            }
        }
        return;
    }
    if (mQuantBit == 16) {
        // FP16
        for (size_t i = 0; i < input_ids.size(); i++) {
            size_t token = input_ids[i];
            TRY_CACHE_TOKEN;
            seek_read(mWeight.get(), mTokenSize, mWeightOffset + token * mTokenSize);
            auto src = (half_float::half*)mWeight.get();
            auto dst_ptr = reinterpret_cast<float*>(dst + i * mHiddenSize);
            for (int j = 0; j < mHiddenSize; j++) {
                dst_ptr[j] = src[j];
            }
        }
        return;
    }
    // bf16
    for (size_t i = 0; i < input_ids.size(); i++) {
        size_t token = input_ids[i];
        TRY_CACHE_TOKEN;
        seek_read(mWeight.get(), mTokenSize, token * mTokenSize);
        int16_t* dst_ptr = reinterpret_cast<int16_t*>(dst + i * mHiddenSize);
        for (int j = 0; j < mHiddenSize; j++) {
            dst_ptr[j * 2]     = 0;
            dst_ptr[j * 2 + 1] = reinterpret_cast<int16_t*>(mWeight.get())[j];
        }
    }
#undef TRY_CACHE_TOKEN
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
