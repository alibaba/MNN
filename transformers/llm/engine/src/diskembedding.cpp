//
//  diskembedding.cpp
//
//  Created by MNN on 2025/04/08.
//  Copyright © 2018, Alibaba Group Holding Limited
//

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

const float* DiskEmbedding::readAlpha(size_t token) {
    auto alpha = mAlpha.get();
    if (mAlphaFp16) {
        const size_t rowBytes = mAlphaRowElems * sizeof(uint16_t);
        seek_read(reinterpret_cast<uint8_t*>(mAlphaHalf.data()), rowBytes, mAlphaOffset + token * rowBytes);
        for (size_t i = 0; i < mAlphaRowElems; ++i) {
            alpha[i] = float(reinterpret_cast<const half_float::half*>(mAlphaHalf.data())[i]);
        }
    } else {
        const size_t rowBytes = mAlphaRowElems * sizeof(float);
        seek_read(reinterpret_cast<uint8_t*>(alpha), rowBytes, mAlphaOffset + token * rowBytes);
    }
    if (mAsymc) {
        for (int64_t n = 0; n < mBlockNum; ++n) {
            alpha[2 * n] = alpha[2 * n] + alpha[2 * n + 1] * mOffset;
        }
    }
    return alpha;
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
            mAlphaOffset = info.alpha_offset;
            mAlphaFp16 = info.alpha_fp16;
            size_t oc = (mAlphaOffset - mWeightOffset) * 8 / mQuantBit / mHiddenSize;
            const size_t alphaElems = info.alpha_size / (mAlphaFp16 ? sizeof(uint16_t) : sizeof(float));
            mOffset = -(1 << (mQuantBit - 1));
            if (alphaElems == mBlockNum * oc) {
                mAsymc = false;
            } else {
                MNN_ASSERT(alphaElems == 2 * mBlockNum * oc);
                mAsymc = true;
            }
            // Only one token's scales are kept; readAlpha loads them next to the weight row.
            mAlphaRowElems = mBlockNum * (mAsymc ? 2 : 1);
            mAlpha.reset(new float[mAlphaRowElems]);
            if (mAlphaFp16) {
                mAlphaHalf.resize(mAlphaRowElems);
            }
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

    if (mAlpha.get()) {
        // quant
        if (mAsymc) {
            for (size_t i = 0; i < input_ids.size(); i++) {
                size_t token = input_ids[i];
                TRY_CACHE_TOKEN;
                seek_read(mWeight.get(), mTokenSize, mWeightOffset + token * mTokenSize);
                auto dptr      = dst + i * mHiddenSize;
                auto alpha_ptr = readAlpha(token);
                for (int n = 0; n < mBlockNum; n++) {
                    auto dst_ptr     = dptr + n * mQuantBlock;
                    uint8_t* src_ptr = mWeight.get() + n * (mQuantBlock * mQuantBit / 8);
                    float zero       = (alpha_ptr + n * 2)[0];
                    float scale      = (alpha_ptr + n * 2)[1];
                    mDequantFunc(src_ptr, dst_ptr, scale, zero, mQuantBlock);
                }
            }
        } else {
            for (size_t i = 0; i < input_ids.size(); i++) {
                size_t token = input_ids[i];
                TRY_CACHE_TOKEN;
                seek_read(mWeight.get(), mTokenSize, mWeightOffset + token * mTokenSize);
                auto dptr      = dst + i * mHiddenSize;
                auto alpha_ptr = readAlpha(token);
                for (int n = 0; n < mBlockNum; n++) {
                    auto dst_ptr     = dptr + n * mQuantBlock;
                    uint8_t* src_ptr = mWeight.get() + n * (mQuantBlock * mQuantBit / 8);
                    float scale      = (alpha_ptr + n)[0];
                    float zero       = mOffset * scale;
                    mDequantFunc(src_ptr, dst_ptr, scale, zero, mQuantBlock);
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

}
}
