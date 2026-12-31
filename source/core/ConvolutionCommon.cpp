//
//  ConvolutionCommon.cpp
//  MNN
//
//  Created by MNN on 2020/03/02.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "ConvolutionCommon.hpp"
#include <limits.h>
#include <math.h>
#include <algorithm>
#include <cstdint>
#include "backend/cpu/compute/CommonOptFunction.h"
#include "backend/cpu/CPUBackend.hpp"
#include "half.hpp"
#include "core/OpCommonUtils.hpp"
#include "MNNFileUtils.h"

#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#include <type_traits>
#endif

namespace MNN {

namespace IDSTDecoder {

static inline void *MNNMemoryAllocAlignZeroAlign(size_t size) {
    return MNNMemoryCallocAlign(size, MNN_MEMORY_ALIGN_DEFAULT);
}

static int ReadBlobDim(BaseLoader* myfile, unsigned int* shape, int shapeBufCnt, bool useInt32) {
    uint8_t uSize = 0;
    myfile->read((char*)&uSize, 1);
    if (uSize > 4) {
        printf("Read shape error!\n");
        return 0;
    }
    int copyLength = uSize;
    if (copyLength > shapeBufCnt) {
        copyLength = shapeBufCnt;
    }
    if (useInt32) {
        myfile->read((char*)shape, sizeof(unsigned int) * copyLength);
    } else {
        uint16_t shape_i16[32] = {0};
        myfile->read((char*)shape_i16, sizeof(uint16_t) * copyLength);
        for (int i = 0; i < copyLength; ++i) {
            shape[i] = shape_i16[i];
        }
    }
    return copyLength;
}

static double _log2(double x) {
    return log(x) / log(2);
}

static uint32_t atLestBitsCnt(uint32_t n) {
    for (uint32_t i = 0; i < 32; i++) {
        int32_t t = n << i;
        if (t < 0)
            return 32 - i - (((t << 1) == 0) ? 1 : 0);
    }
    return 0;
}

static void SplitBufToArray(uint8_t *buf, size_t bufLen, uint8_t *arr, size_t arrLen, size_t iNeedBits) {
    unsigned char cMask = (1 << (iNeedBits)) - 1;
    unsigned char *tmp  = (unsigned char *)buf;
    int iOffset         = 0;
    for (unsigned int i = 0; i < arrLen; i++) {
        unsigned char idx = 0;
        long uShift       = 8 - iNeedBits - iOffset % 8;
        if (uShift < 0) {
            idx = (tmp[iOffset / 8] << (0 - uShift)) & cMask;
            idx |= (tmp[(iOffset / 8) + 1] >> (8 + uShift)) & cMask;
        } else {
            idx = (tmp[iOffset / 8] >> uShift) & cMask;
        }
        iOffset += iNeedBits;
        if (iOffset % 8 == 0) {
            tmp += iOffset / 8;
            iOffset = 0;
        }
        arr[i] = idx;
    }
}

// fixme!!! not efficiency
typedef struct _SIMPLE_SET {
    int8_t *UniSet;
    uint32_t UniSetSize;
    uint32_t CurUniCnt;
} SIMPLE_SET, *PSIMPLE_SET;

static PSIMPLE_SET CreateSimpleSet(uint32_t maxSize) {
    PSIMPLE_SET set = (PSIMPLE_SET)calloc(1, sizeof(SIMPLE_SET));
    if (set == nullptr)
        return nullptr;
    set->UniSet     = (int8_t *)calloc(maxSize, sizeof(int8_t));
    set->UniSetSize = maxSize;
    set->CurUniCnt  = 0;
    return set;
}

static void SimpleRank(int8_t *data, uint32_t cnt, int up) {
    if (up) {
        for (uint32_t i = 0; i < cnt; i++) {
            for (uint32_t j = i + 1; j < cnt; j++) {
                if (data[i] > data[j]) {
                    int8_t tmp = data[i];
                    data[i]    = data[j];
                    data[j]    = tmp;
                }
            }
        }
    } else {
        for (uint32_t i = 0; i < cnt; i++) {
            for (uint32_t j = i + 1; j < cnt; j++) {
                if (data[i] < data[j]) {
                    int8_t tmp = data[i];
                    data[i]    = data[j];
                    data[j]    = tmp;
                }
            }
        }
    }
}

static void InsertSimpleSet(PSIMPLE_SET set, int8_t value) {
    if (set->CurUniCnt >= set->UniSetSize)
        return;
    for (uint32_t i = 0; i < set->CurUniCnt; i++) {
        if (set->UniSet[i] == value)
            return;
    }
    set->UniSet[set->CurUniCnt++] = value;
    //    SimpleRank(set->UniSet, set->CurUniCnt, 1);
}

static void DestorySimpleSet(PSIMPLE_SET set) {
    if (set->UniSet != nullptr)
        free(set->UniSet);
    free(set);
}

typedef struct _SIMPLE_MAP {
    int8_t *CharCharMap;
    uint32_t CharMapSize;
    uint32_t CurMapCnt;
} SIMPLE_MAP, *PSIMPLE_MAP;

static PSIMPLE_MAP CreateSimpleMap(uint32_t MaxCnt) {
    PSIMPLE_MAP map = (PSIMPLE_MAP)calloc(1, sizeof(SIMPLE_MAP));
    if (map == nullptr)
        return nullptr;
    map->CharMapSize = MaxCnt * sizeof(int8_t);
    map->CurMapCnt   = 0;
    map->CharCharMap = (int8_t *)calloc(1, MaxCnt * 2);
    return map;
}

static void DestroySimpleMap(PSIMPLE_MAP map) {
    if (map->CharCharMap)
        free(map->CharCharMap);
    free(map);
}

static void InsertMap(PSIMPLE_MAP map, int8_t k, int8_t v) {
    for (uint32_t i = 0; i < map->CurMapCnt; i++) {
        if (map->CharCharMap[i * 2] == k) {
            map->CharCharMap[i * 2 + 1] = v;
            return;
        }
    }
    if (map->CurMapCnt >= map->CharMapSize)
        return;
    map->CharCharMap[map->CurMapCnt * 2]     = k;
    map->CharCharMap[map->CurMapCnt * 2 + 1] = v;
    map->CurMapCnt++;
}

static int8_t FindInMap(PSIMPLE_MAP map, int8_t k, int *found) {
    for (uint32_t i = 0; i < map->CurMapCnt; i++) {
        if (map->CharCharMap[i * 2] == k) {
            if (found != nullptr)
                *found = 1;
            return map->CharCharMap[i * 2 + 1];
        }
    }
    if (found != nullptr)
        *found = 0;
    return 0;
}

static bool isLinearSample(const std::vector<int8_t>& sample, int bit) {
    const int offset = 1 << (bit - 1);
    const int size = 1 << bit;
    if (sample.size() != size) {
        return false;
    }
    for (int i = 0; i < sample.size(); i++) {
        if (static_cast<int>(sample[i]) != i - offset) {
            return false;
        }
    }
    return true;
}

static void ReadQuanInfo(BaseLoader* s, size_t* len, ConvolutionCommon::Int8Common* result, bool shapeInt32) {
    *len  = 1;
    // blob shape
    unsigned int shape[32] = {0};
    uint32_t shapeDim = (uint32_t)ReadBlobDim(s, shape, 32, shapeInt32);
    if (shapeDim == 0 || shapeDim > 32)
        return;
    for (uint32_t i = 0; i < shapeDim; i++)
        *len *= shape[i];

    // sample
    uint32_t sampleCnt = 0;
    s->read((char*)&sampleCnt, 1);
    if (sampleCnt == 0) {
        sampleCnt = 256;
    }
    result->weightMap.resize(sampleCnt);
    auto samples = result->weightMap.data();
    if (samples == nullptr)
        return;
    s->read((char*)samples, sampleCnt);
    SimpleRank(samples, sampleCnt, 1);
    uint32_t idxBitsCnt = atLestBitsCnt(sampleCnt);
    result->canUseInt4 = idxBitsCnt == 4;
}

static int8_t* ReadQuanData_c(BaseLoader* s, size_t* len, ConvolutionCommon::Int8Common* result, bool shapeInt32,
                              bool hasScaleInt, bool forceQuant, bool forceFloat, void*& outputPtr,
                              const ConvolutionCommon::WeightAllocator& allocWeight,
                              bool* outOfMemory = nullptr) {
    int8_t *blob      = nullptr;
    uint8_t *idxBuf   = nullptr;
    size_t dataCnt = 1;
    do {
        // blob shape
        unsigned int shape[32] = {0};
        uint32_t shapeDim = (uint32_t)ReadBlobDim(s, shape, 32, shapeInt32);
        if (shapeDim == 0 || shapeDim > 32)
            break;
        for (uint32_t i = 0; i < shapeDim; i++)
            dataCnt *= shape[i];

        // sample
        uint32_t sampleCnt = 0;
        s->read((char*)&sampleCnt, 1);
        if (sampleCnt == 0) {
            sampleCnt = 256;
        }
        result->weightMap.resize(sampleCnt);
        auto samples = result->weightMap.data();
        if (samples == nullptr)
            break;
        s->read((char*)samples, sampleCnt);
        SimpleRank(samples, sampleCnt, 1);
        uint32_t idxBitsCnt = atLestBitsCnt(sampleCnt);
        idxBitsCnt = idxBitsCnt < 1 ? 1 : idxBitsCnt;
        bool linear = isLinearSample(result->weightMap, idxBitsCnt);
        // index
        const bool allowOutputPtr = forceQuant || (!forceFloat && hasScaleInt);
        bool canDirect = linear && (idxBitsCnt == 4 || idxBitsCnt == 8) && (forceQuant || idxBitsCnt == 8);
        size_t idxBufSize   = ceil(idxBitsCnt * dataCnt * 0.125);
        if (allowOutputPtr && canDirect && outputPtr == nullptr && allocWeight) {
            outputPtr = allocWeight(idxBufSize, (int)idxBitsCnt);
        }
        bool canSetOutputPtr = allowOutputPtr && (outputPtr != nullptr);
        bool directSet = canSetOutputPtr && canDirect;
        if(directSet) {
            idxBuf = (uint8_t *)outputPtr;
        } else {
            idxBuf              = (uint8_t *)MNNMemoryAllocAlign(idxBufSize, MNN_MEMORY_ALIGN_DEFAULT);
        }
        if (nullptr == idxBuf) {
            MNN_ERROR("Not enought memory\n");
            if (outOfMemory) {
                *outOfMemory = true;
            }
            break;
        }
        s->read((char*)idxBuf, idxBufSize);
        if (linear) {
            result->originBits = idxBitsCnt;
        }
        if (linear && (idxBitsCnt == 4 || idxBitsCnt == 8)) {
            if (!forceQuant && idxBitsCnt == 4) {
                // back to float, 4bit to 8bit
                *len = dataCnt;
                if(canSetOutputPtr) {
                    blob = (int8_t *)outputPtr;
                } else {
                    blob  = (int8_t *)MNNMemoryAllocAlignZeroAlign((size_t)UP_DIV(dataCnt, 2) * 2);
                }
                for (int i = 0; i < idxBufSize; i++) {
                    int val = idxBuf[i];
                    int x1 = val / 16;
                    int x2 = val % 16;
                    blob[2 * i] = x1 - 8;
                    blob[2 * i + 1] = x2 - 8;
                }
            } else {
                // keep quant
                blob = (int8_t*)idxBuf;
                idxBuf = nullptr;
                if (idxBitsCnt == 4) {
                    result->canUseInt4 = true;
                } else {
                    for (int i = 0; i < idxBufSize; i++) {
                        blob[i] = (int)blob[i] - 128;
                    }
                }
                *len = idxBufSize;
            }
        } else {
            bool isBlobOutput = !(result->originBits <= 4 && forceQuant);
#ifndef MNN_SUPPORT_SUB4BIT_WEIGHT
            // Without repacking, the expanded weights fit the caller's int8 buffer.
            if (result->originBits == 2 || result->originBits == 3) {
                isBlobOutput = true;
            }
#endif
            if(isBlobOutput && canSetOutputPtr) {
                blob = (int8_t *)outputPtr;
            } else {
                blob  = (int8_t *)MNNMemoryAllocAlignZeroAlign((size_t)UP_DIV(dataCnt, 2) * 2);
            }
            if (nullptr == blob) {
                if (outOfMemory) {
                    *outOfMemory = true;
                }
                break;
            }
            bool success = true;
            int offset = (1 << (idxBitsCnt-1));
            do {
                if (linear) {
                    SplitBufToArray(idxBuf, (uint32_t)idxBufSize, (uint8_t*)blob, (uint32_t)dataCnt, (uint32_t)idxBitsCnt);
                    auto src = (uint8_t*)blob;
                    auto dst = blob;
                    for (int i=0; i<dataCnt; ++i) {
                        dst[i] = (int)src[i] - offset;
                    }
                    break;
                }
                // split index value into bytes
                uint8_t* idxBytes = (uint8_t *)MNNMemoryAllocAlignZeroAlign(dataCnt * sizeof(uint8_t));
                if (nullptr == idxBytes && outOfMemory) {
                    *outOfMemory = true;
                }
                if (idxBitsCnt == 0 || nullptr == idxBytes) {
                    success = false;
                    break;
                }
                SplitBufToArray(idxBuf, (uint32_t)idxBufSize, idxBytes, (uint32_t)dataCnt, (uint32_t)idxBitsCnt);
                int i = 0;
                for (; i < dataCnt; i++) {
                    if (idxBytes[i] >= sampleCnt) {
                        MNN_PRINT("iNeedBits is %u\nRead quan weights error with idx:%d\n", idxBitsCnt, (int)idxBytes[i]);
                        success = false;
                        break;
                    }
                    blob[i] = samples[idxBytes[i]];
                }
                MNNMemoryFreeAlign(idxBytes);
            } while (false);

            if (!success && !(isBlobOutput && canSetOutputPtr)) {
                MNNMemoryFreeAlign(blob);
                blob = nullptr;
                break;
            }
            if (len) {
                *len = blob ? dataCnt : 0;
            }
            if (result->originBits == 4 && forceQuant) {
                // Reduce blob to 4 bit
                result->canUseInt4 = true;
                auto sizeDiv2 = UP_DIV(dataCnt, 2);
                int8_t* newBlob;
                if(canSetOutputPtr) {
                    newBlob = (int8_t *)outputPtr;
                } else {
                    newBlob  = (int8_t *)MNNMemoryAllocAlign((size_t)sizeDiv2, MNN_MEMORY_ALIGN_DEFAULT);
                }
                for (int i=0; i<sizeDiv2; ++i) {
                    auto s0 = blob[2*i+0] + 8;
                    auto s1 = blob[2*i+1] + 8;
                    newBlob[i] = (s0 << 4) + s1;
                }
                MNNMemoryFreeAlign(blob);
                blob = newBlob;
            }
#ifdef MNN_SUPPORT_SUB4BIT_WEIGHT
            else if ((result->originBits == 2 || result->originBits == 3) && forceQuant) {
                // Keep blob as one byte per weight; conv executor will pack to w2/w3 layout.
                if (result->originBits == 2) {
                    result->canUseInt2 = true;
                } else {
                    result->canUseInt3 = true;
                }
            }
#endif
        }
    } while (0);

    if (idxBuf != nullptr)
        MNNMemoryFreeAlign(idxBuf);

    return blob;
}

#ifdef MNN_EXPERT_STREAMING
// Sizes an IDST blob from its leading bytes, mirroring ReadQuanData_c: shape, sample table, packed
// indexes. count is the element count the model declares; the header may not enlarge it.
static bool MeasureQuanHead(const uint8_t* head, size_t bytes, int64_t count, bool shapeInt32, int64_t& headBytes,
                            int64_t& indexBytes, int* storageBits) {
    const size_t dimBytes = shapeInt32 ? 4 : 2;
    size_t cursor = 0;
    if (bytes < 1) {
        return false;
    }
    const uint8_t dims = head[cursor++];
    if (dims == 0 || dims > 32 || bytes < cursor + dims * dimBytes) {
        return false;
    }
    int64_t elements = 1;
    for (int i = 0; i < dims; ++i) {
        uint32_t dim;
        if (shapeInt32) {
            ::memcpy(&dim, head + cursor, sizeof(dim));
        } else {
            uint16_t narrow;
            ::memcpy(&narrow, head + cursor, sizeof(narrow));
            dim = narrow;
        }
        cursor += dimBytes;
        if (dim == 0 || dim > INT64_MAX / elements) {
            return false;
        }
        elements *= dim;
    }
    if (elements != count || bytes < cursor + 1) {
        return false;
    }
    const int samples = head[cursor++] ? head[cursor - 1] : 256;
    headBytes = cursor + samples;
    const int indexBits = std::max<uint32_t>(atLestBitsCnt(samples), 1);
    indexBytes = ((int64_t)indexBits * count + 7) / 8;
    if (nullptr == storageBits) {
        return true;
    }
    if (bytes < headBytes) {
        return false;
    }
    // Width ReadQuanData_c ends up with under forceQuant: a linear 4/8-bit table stays packed and a
    // non-linear one is one byte per weight; 0 marks the W2/W3 tables, which have no slot here.
    std::vector<int8_t> sample(head + cursor, head + cursor + samples);
    *storageBits = !isLinearSample(sample, indexBits)   ? 8
                   : indexBits == 4                     ? 4
                   : (indexBits == 2 || indexBits == 3) ? 0
                                                        : 8;
    return true;
}
#endif

static int8_t *ReadSparseQuanData_c(BaseLoader* myfile, size_t* len, const float* alpha_ptr, size_t alpha_size, ConvolutionCommon::Int8Common* result, const IDSTQuan* quan, bool forceQuant, bool forceFloat, void* outputPtr) {
    unsigned int shape[32];
    uint32_t ucMapSize = 0;
    bool useInt32 = quan->shapeInt32();
    PSIMPLE_SET setWeight = CreateSimpleSet(256);
    if (setWeight == nullptr) {
        return nullptr;
    }
    std::shared_ptr<unsigned int> __autoReleaseSetWeight(nullptr, [setWeight](void *) { DestorySimpleSet(setWeight); });
    unsigned int nnz;
    unsigned char iIdxNeedBits;
    int8_t *blob = nullptr;
    // 1. weights blob shape(unsigned int32)
    int ShapeDim = ReadBlobDim(myfile, shape, 32, useInt32);
    if (ShapeDim <= 0 || ShapeDim > 32) {
        return nullptr;
    }
    size_t Size = sizeof(int8_t);
    for (int i = 0; i < ShapeDim; i++) {
        if (shape[i] == 0 || Size > SIZE_MAX / shape[i]) {
            return nullptr;
        }
        Size *= shape[i];
    }
    bool canSetOutputPtr =  outputPtr != nullptr;
    if(!forceQuant && (forceFloat || !quan->has_scaleInt())) {
        canSetOutputPtr = false;
    }
    if(canSetOutputPtr) {
        blob = (int8_t *)outputPtr;
    } else {
        blob = (int8_t *)MNNMemoryAllocAlignZeroAlign((size_t)Size);
    }
    if (blob == nullptr)
        return nullptr;
    auto freeBlob = [&]() {
        if (!canSetOutputPtr && blob != nullptr) {
            MNNMemoryFreeAlign(blob);
            blob = nullptr;
        }
    };
    // 2. nnz
    if (!myfile->read((char*)&nnz, 4) || nnz > static_cast<unsigned int>(INT_MAX)) {
        freeBlob();
        return nullptr;
    }
    // 3. max_step use # bits () (unsigned char)
    if (!myfile->read((char*)&iIdxNeedBits, 1) || iIdxNeedBits > 8) {
        freeBlob();
        return nullptr;
    }
    // read idx array
    // 4. buf for steps ceil(nnz*step need bits/8)
    AutoStorage<unsigned char> arrIdxBuffer(nnz);
    unsigned char *arrIdx = arrIdxBuffer.get();
    if (nnz > 0 && nullptr == arrIdx) {
        freeBlob();
        return nullptr;
    }
    {
        size_t bufLen = (size_t)(ceil(0.125 * iIdxNeedBits * nnz));
        char *buf     = (char *)MNNMemoryAllocAlignZeroAlign(bufLen * sizeof(char));
        if (bufLen > 0 && nullptr == buf) {
            freeBlob();
            return nullptr;
        }
        if (bufLen > 0 && !myfile->read((char*)buf, bufLen)) {
            MNNMemoryFreeAlign(buf);
            freeBlob();
            return nullptr;
        }
        SplitBufToArray((uint8_t *)buf, (uint32_t)bufLen, (uint8_t *)arrIdx, (uint32_t)nnz, (uint32_t)iIdxNeedBits);
        MNNMemoryFreeAlign(buf);
    }
    // 5. Avalable values Count(unsigned char)
    if (!myfile->read((char*)&ucMapSize, 1)) {
        freeBlob();
        return nullptr;
    }
    if (0 == ucMapSize) {
        ucMapSize = 256;
    }
    result->weightMap.resize(ucMapSize);
    // 6. valueset(signed char * valueset_size)
    for (uint32_t i = 0; i < ucMapSize; i++) {
        int8_t tmp;
        if (!myfile->read((char*)&tmp, 1)) {
            freeBlob();
            return nullptr;
        }
        InsertSimpleSet(setWeight, tmp);
        result->weightMap[i] = tmp;
    }
    SimpleRank(setWeight->UniSet, setWeight->CurUniCnt, 1);
    // map<unsigned char, signed char> mapWeight;
    PSIMPLE_MAP mapWeight = CreateSimpleMap(256);
    if (mapWeight == nullptr) {
        freeBlob();
        return nullptr;
    }
    std::shared_ptr<unsigned int> __autoReleaseMapWeight(nullptr, [mapWeight](void *) { DestroySimpleMap(mapWeight); });

    for (int i = 0; i < setWeight->CurUniCnt; i++) {
        InsertMap(mapWeight, i, setWeight->UniSet[i]);
    }
    //    unsigned char iIdx = 0;
    // 7. none zero weights indexes(nnz*ceil(log2(Avalable_values_Count))/8)
    AutoStorage<unsigned char> arrWeightIdxBuffer(nnz);
    unsigned char *arrWeightIdx = arrWeightIdxBuffer.get();
    if (nnz > 0 && nullptr == arrWeightIdx) {
        freeBlob();
        return nullptr;
    }
    int iDataNeedBits = (int)ceil(_log2(ucMapSize));
    iDataNeedBits = iDataNeedBits < 1 ? 1 : iDataNeedBits;
    {
        size_t bufLen     = (size_t)(ceil(0.125 * iDataNeedBits * nnz));
        char *buf         = (char *)MNNMemoryAllocAlignZeroAlign(bufLen * sizeof(char));
        if (bufLen > 0 && nullptr == buf) {
            freeBlob();
            return nullptr;
        }
        if (bufLen > 0 && !myfile->read((char*)buf, bufLen)) {
            MNNMemoryFreeAlign(buf);
            freeBlob();
            return nullptr;
        }
        SplitBufToArray((uint8_t *)buf, (uint32_t)bufLen, (uint8_t *)arrWeightIdx, (uint32_t)nnz,
                        (uint32_t)iDataNeedBits);
        MNNMemoryFreeAlign(buf);
    }
    // set blob data with idx and weight idx
    {
        if (alpha_ptr != nullptr && alpha_size == 2 * shape[0]) {
            const int min_value = -(1 << (iDataNeedBits - 1));
            auto alphaPtr = alpha_ptr;
            auto area = Size / shape[0];
            for (uint32_t i = 0; i < shape[0]; i++) {
                float min = alphaPtr[2*i];
                float scale = alphaPtr[2*i+1];
                int zeroQuant = min_value;
                if (scale > 1e-6) {
                    zeroQuant = round((0.0f - min) / scale) + min_value;
                }
                memset(blob+area*i, zeroQuant, area * sizeof(signed char));
            }
        } else {
            memset(blob, 0, Size * sizeof(signed char)); //backward compability with previous symmetric weight quant
        }
        size_t iPreIdx = 0;
        for (uint32_t i = 0; i < nnz; i++) {
            if (static_cast<size_t>(arrIdx[i]) >= Size - iPreIdx) {
                MNN_ERROR("Sparse quan weight index out of range\n");
                freeBlob();
                return nullptr;
            }
            iPreIdx += arrIdx[i];
            int found    = 0;
            int8_t value = FindInMap(mapWeight, arrWeightIdx[i], &found);
            if (!found && outputPtr == nullptr) {
                MNN_ERROR("Read quan weights error with idx:%d\n", arrWeightIdx[i]);
                freeBlob();
                return nullptr;
            }
            blob[iPreIdx] = value;
        }
    }
    *len = Size;
    return blob;
}

} // namespace IDSTDecoder


int ConvolutionCommon::getQuantBitFromExternalFile(const Op* op) {
    auto conv = op->main_as_Convolution2D();
    auto quan = conv->quanParameter();
    if (USE_EXTERNAL_DATA(conv) && quan != nullptr) {
        if (4 == quan->type()) {
            return 8;
        }
        if (1 != quan->type()) {
            // Can't compute
            return 0;
        }
        auto external_info = conv->external()->data();
        size_t buffer_size = external_info[1];
        size_t weightLength = (size_t)conv->common()->inputCount() * conv->common()->outputCount() * conv->common()->kernelX() * conv->common()->kernelY();
        // Weight Dim size + dim * sizeof(DimData), dim = 2
        int upperBound = 1;
        if (conv->common()->inputCount() > 65535 || conv->common()->outputCount() > 65535) { // 65535: max(uint16_t)
            upperBound += 8; // shape dimension saved as type:int32_t
        } else {
            upperBound += 4; // shape dimension saved as type:int16_t
        }
        upperBound += 1;
        auto remain = buffer_size - upperBound;
        // table(2^n) + [(weightLength * n +7) / 8] = remain, compute n
        int bits = floorf((float)(remain) / (float)weightLength * 8.0f);
        if ((1<<bits) + UP_DIV(weightLength * bits, 8) != remain) {
            for (int i=2; i<=8; ++i) {
                if ((1<<i) + UP_DIV(weightLength * i, 8) == remain) {
                    bits = i;
                    break;
                }
            }
        }
        return bits;
    }
    return 0;
}

#ifdef MNN_EXPERT_STREAMING
bool ConvolutionCommon::measureQuantWeight(const uint8_t* head, size_t bytes, int64_t count, bool shapeInt32,
                                           int64_t& headBytes, int64_t& indexBytes, int* storageBits) {
    return IDSTDecoder::MeasureQuanHead(head, bytes, count, shapeInt32, headBytes, indexBytes, storageBits);
}

int8_t* ConvolutionCommon::decodeQuantWeight(BaseLoader* loader, size_t* length, Int8Common* result, bool shapeInt32,
                                             bool forceFloat, void* outputPtr, bool* outOfMemory) {
    return IDSTDecoder::ReadQuanData_c(loader, length, result, shapeInt32, false, true, forceFloat, outputPtr,
                                       WeightAllocator(), outOfMemory);
}
#endif

void ConvolutionCommon::applyQuantMetadata(Int8Common* result, float minimum, float quantScale, bool legacyInt8) {
    if (result->asymmetric) {
        // clampMin is minVal in asymmetric quant, clampMin = -(2^(bit)); the old default is -128.
        const float clampMin = minimum == 0 ? -128 : minimum;
        if (clampMin < 0) {
            // The fold runs in fp32; force the lazy fill when the disk form is fp16.
            result->getAlphaFloat();
            for (int o = 0; o < result->alphaSize / 2; ++o) {
                result->alpha.get()[2 * o] = result->alpha.get()[2 * o] - clampMin * result->alpha.get()[2 * o + 1];
            }
        }
    }
    // Old type 4 models store 0 here and must not be rescaled.
    const float extraFactor = legacyInt8 ? 1.0f : quantScale;
    if (extraFactor != 1.0f) {
        result->getAlphaFloat();
        for (int o = 0; o < result->alpha.size(); ++o) {
            result->alpha.get()[o] *= extraFactor;
        }
    }
}
// Validate before narrowing to AutoStorage's int element count. Include the
// alignment overhead added by MNNMemoryAllocAlign in the size_t limit.
static bool externalElementCount(int64_t bytes, size_t elementBytes, int& count) {
    if (bytes < 0 || bytes % elementBytes != 0 || bytes / elementBytes > INT_MAX ||
        (uint64_t)bytes > SIZE_MAX - sizeof(void*) - MNN_MEMORY_ALIGN_DEFAULT) {
        MNN_ERROR("Invalid external weight length: %lld\n", (long long)bytes);
        return false;
    }
    count = (int)(bytes / elementBytes);
    return true;
}

#if defined(__aarch64__) && defined(__AARCH64EL__)
static float readFp16Weight(const uint8_t* src) {
    static_assert(sizeof(half_float::half) == 2, "FP16 weights use two-byte values");
    static_assert(std::is_trivially_copyable<half_float::half>::value, "FP16 weights can be copied as bytes");
    half_float::half value;
    ::memcpy(&value, src, sizeof(value));
    return float(value);
}

static void widenFp16Weights(const uint8_t* src, float* dst, size_t count) {
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const uint16x8_t bits = vreinterpretq_u16_u8(vld1q_u8(src + 2 * i));
        const uint16x8_t exponents = vandq_u16(bits, vdupq_n_u16(0x7c00));
        if (vminvq_u16(exponents) == 0 || vmaxvq_u16(exponents) == 0x7c00) {
            // Preserve the software decoder subnormal and Inf/NaN behavior bit-identically.
            for (size_t j = i; j < i + 8; ++j) {
                dst[j] = readFp16Weight(src + 2 * j);
            }
        } else {
            vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(bits))));
            vst1q_f32(dst + i + 4, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(bits))));
        }
    }
    for (; i < count; ++i) {
        dst[i] = readFp16Weight(src + 2 * i);
    }
}
#endif

std::shared_ptr<ConvolutionCommon::Int8Common> ConvolutionCommon::load(const Op* op, Backend* backend, bool forceFloat,
                                                                    bool forceInt8, void* weightPtr, bool allowFp16Alpha) {
    return load(op, backend, forceFloat, forceInt8, weightPtr, allowFp16Alpha, WeightAllocator());
}

std::shared_ptr<ConvolutionCommon::Int8Common> ConvolutionCommon::load(const Op* op, Backend* backend, bool forceFloat,
                                                                    bool forceInt8, void* weightPtr, bool allowFp16Alpha,
                                                                    const WeightAllocator& allocWeight) {
    auto conv = op->main_as_Convolution2D();
    auto quan = conv->quanParameter();
    std::shared_ptr<ConvolutionCommon::Int8Common> result(new Int8Common);
    result->quan = quan;
    if (quan->type() == QUANT_FP8_E4M3) {
#ifndef MNN_METAL_FP8
        // Do not interpret raw E4M3 bytes as an integer codebook in stripped builds.
        return nullptr;
#else
        const int8_t* data = quan->buffer() ? quan->buffer()->data() : nullptr;
        size_t count = quan->buffer() ? quan->buffer()->size() : 0;
        std::unique_ptr<int8_t[]> externalData;
        if (data == nullptr && USE_EXTERNAL_DATA(conv) && op->externalPath()) {
            auto info = conv->external();
            int elements = 0;
            if (info->size() < 2 || !externalElementCount(info->Get(1), 1, elements) || info->Get(0) < 0 ||
                info->Get(0) > INT64_MAX - info->Get(1)) {
                return nullptr;
            }
            count = elements;
            externalData.reset(new int8_t[count]);
            FileLoader loader(op->externalPath()->c_str(), true);
            if (!loader.valid() || loader.offset(info->Get(0)) != 0 || !loader.read((char*)externalData.get(), count)) {
                return nullptr;
            }
            data = externalData.get();
        }
        if (data == nullptr || count == 0 || count > INT_MAX) {
            return nullptr;
        }
        auto common = conv->common();
        if (common->outputCount() <= 0 || common->group() <= 0 || common->inputCount() < 0 ||
            common->kernelX() <= 0 || common->kernelY() <= 0) {
            return nullptr;
        }
        const size_t kernelArea = size_t(common->kernelX()) * common->kernelY();
        const size_t channels = count / common->outputCount();
        if (count % common->outputCount() != 0 || channels % kernelArea != 0 ||
            (common->inputCount() > 0 &&
             (common->inputCount() % common->group() != 0 ||
              channels / kernelArea != size_t(common->inputCount() / common->group())))) {
            return nullptr;
        }
        if (forceInt8 && backend && backend->type() == MNN_FORWARD_METAL) {
            if (weightPtr != nullptr) {
                result->weight.set((int8_t*)weightPtr, false);
            } else {
                result->weight.reset((int)count);
            }
            if (result->weight.get() == nullptr) {
                return nullptr;
            }
            ::memcpy(result->weight.get(), data, count);
        } else {
            if (weightPtr != nullptr) {
                result->weightFloat.set((float*)weightPtr, false);
            } else {
                result->weightFloat.reset((int)count);
            }
            if (result->weightFloat.get() == nullptr) {
                return nullptr;
            }
            for (size_t i = 0; i < count; ++i) {
                const uint8_t bits = (uint8_t)data[i];
                const unsigned magnitude = bits & 0x7f;
                const unsigned exponent = magnitude >> 3;
                const unsigned mantissa = magnitude & 7;
                float value = magnitude == 0x7f ? NAN :
                    (exponent == 0 ? ldexpf((float)mantissa, -9) : ldexpf((float)(8 + mantissa), (int)exponent - 10));
                result->weightFloat.get()[i] = bits & 0x80 ? -value : value;
            }
        }
        return result;
#endif
    }
    size_t buffer_size = 0, alpha_size = 0;
    const int8_t* buffer_ptr = nullptr;
    const float* alpha_ptr = nullptr;
    std::unique_ptr<int8_t[]> external_buffer;
    size_t weightLength = 0;
    int8_t *buffer        = nullptr;
    bool useCachedMmap = false;
    if (backend && backend->getRuntime()) {
        useCachedMmap = backend->getRuntime()->hint().useCachedMmap > 1;
    }
    if (USE_EXTERNAL_DATA(conv) && op->externalPath() && quan->type() == 8) {
        auto externalInfo = conv->external()->data();
        int weightCount = 0;
        if (!externalElementCount(externalInfo[1], sizeof(float), weightCount) || weightCount == 0 ||
            externalInfo[0] < 0 || externalInfo[0] > INT64_MAX - externalInfo[1]) {
            return nullptr;
        }
        std::unique_ptr<FileLoader> external(new FileLoader(op->externalPath()->c_str()));
        if (external->offset(externalInfo[0]) != 0 || !external->valid()) {
            return nullptr;
        }
        if(weightPtr != nullptr) {
            result->weightFloat.set((float *)weightPtr, false);
        } else {
            result->weightFloat.reset(weightCount);
        }
        if (result->weightFloat.get() == nullptr ||
            !external->read((char*)result->weightFloat.get(), externalInfo[1])) {
            return nullptr;
        }
        return result;
    }
    // scaleStorage scalar survives weight externalization, unlike the alphaFp16 vector.
    const bool alphaIsFp16 = (quan->scaleStorage() == ScaleStorageType_FP16);
    if (USE_EXTERNAL_DATA(conv) && (op->externalPath() || useCachedMmap) && quan->buffer() == nullptr) {
        if (conv->external()->size() < 3) {
            return nullptr;
        }
        auto external_info = conv->external()->data();
        const size_t alphaElemBytes = alphaIsFp16 ? sizeof(uint16_t) : sizeof(float);
        int alphaCount = 0;
        if (!externalElementCount(external_info[2], alphaElemBytes, alphaCount) || external_info[0] < 0 ||
            external_info[1] < 0 || (uint64_t)external_info[1] > SIZE_MAX ||
            external_info[0] > INT64_MAX - external_info[1] ||
            external_info[0] + external_info[1] > INT64_MAX - external_info[2]) {
            return nullptr;
        }
        buffer_size = (size_t)external_info[1];
        alpha_size = alphaCount;
        result->alphaSize = alpha_size;
        if (useCachedMmap) {
            weightLength = conv->common()->inputCount() * conv->common()->outputCount() * conv->common()->kernelX() * conv->common()->kernelY();
            result->originBits = getQuantBitFromExternalFile(op);
            // Replay the layout selected by ReadQuanData_c. Without sub-4-bit packing,
            // INT2 and INT3 weights are expanded to INT8 on the first load.
            result->canUseInt4 = result->originBits == 4;
#ifdef MNN_SUPPORT_SUB4BIT_WEIGHT
            result->canUseInt2 = forceInt8 && result->originBits == 2;
            result->canUseInt3 = forceInt8 && result->originBits == 3;
#endif
        } else {
            // external data
            std::unique_ptr<FileLoader> external_file(new FileLoader(op->externalPath()->c_str()));
            if (external_file->offset(external_info[0]) != 0 || !external_file->valid()) {
                return nullptr;
            }
            if (0 != buffer_size) {
                if (1 == quan->type() && !forceFloat) {
                    buffer = IDSTDecoder::ReadQuanData_c(external_file.get(), &weightLength, result.get(),
                                                         quan->shapeInt32(), quan->has_scaleInt(), forceInt8,
                                                         forceFloat, weightPtr, allocWeight);
                    if(weightLength == 0){
                        MNN_PRINT("ReadQuanData_c return weightLength is 0, maybe the weight data is invalid\n");
                        return nullptr;
                    }
                } else {
                    external_buffer.reset(new int8_t[buffer_size]);
                    buffer_ptr = external_buffer.get();
                    if (!external_file->read((char*)buffer_ptr, buffer_size)) {
                        return nullptr;
                    }
                }
            }
            // The decoder's temporary buffer is not owned by result until below.
            std::unique_ptr<void, decltype(&MNNMemoryFreeAlign)> decodedBuffer(
                buffer == weightPtr ? nullptr : buffer, MNNMemoryFreeAlign);
            if (0 != alpha_size) {
                if (alphaIsFp16) {
                    result->alphaIsFp16 = true;
                    result->alphaHalf.reset(alphaCount);
                    if (nullptr == result->alphaHalf.get()) {
                        MNN_PRINT("Alloc memory error for extract idst int8\n");
                        return nullptr;
                    }
                    if (!external_file->read((char*)result->alphaHalf.get(), external_info[2])) {
                        return nullptr;
                    }
                } else {
                    result->alpha.reset(alphaCount);
                    if (nullptr == result->alpha.get()) {
                        MNN_PRINT("Alloc memory error for extract idst int8\n");
                        return nullptr;
                    }
                    alpha_ptr = result->alpha.get();
                    if (!external_file->read((char*)alpha_ptr, external_info[2])) {
                        return nullptr;
                    }
                }
            }
            decodedBuffer.release();
        }
    } else {
        if (quan->buffer()) {
            buffer_size = quan->buffer()->size();
            buffer_ptr = quan->buffer()->data();
        }
        if (alphaIsFp16) {
            alpha_size = quan->alphaFp16()->size();
            result->alphaSize = alpha_size;
            result->alphaIsFp16 = true;
            result->alphaHalf.reset((int)alpha_size);
            if (nullptr == result->alphaHalf.get()) {
                MNN_PRINT("Alloc memory error for extract idst int8\n");
                return nullptr;
            }
            ::memcpy(result->alphaHalf.get(), quan->alphaFp16()->data(), alpha_size * sizeof(int16_t));
        } else if (quan->alpha()) {
            alpha_size = quan->alpha()->size();
            alpha_ptr = quan->alpha()->data();
            result->alphaSize = alpha_size;
            result->alpha.reset((int)alpha_size);
            if (nullptr == result->alpha.get()) {
                MNN_PRINT("Alloc memory error for extract idst int8\n");
                return nullptr;
            }
            ::memcpy(result->alpha.get(), alpha_ptr, alpha_size * sizeof(float));
        }
    }
    const bool cpuFamily = backend && (backend->type() == MNN_FORWARD_CPU || backend->type() == MNN_FORWARD_CPU_EXTENSION);
    if (nullptr == alpha_ptr && result->alphaHalf.get() != nullptr && !cpuFamily && !allowFp16Alpha) {
        alpha_ptr = result->getAlphaFloat();
    }
    // Sparse paths below need fp32 alpha; lazy-fill from alphaHalf if disk was fp16.
    if ((quan->index() != nullptr || 2 == quan->type()) && nullptr == alpha_ptr && result->alphaHalf.get() != nullptr) {
        alpha_ptr = result->getAlphaFloat();
    }
    if (quan->index() != nullptr) {
        if (forceFloat) {
            // Expand sparse to dense
            const int weightSize = quan->weightSize();
            if (weightSize <= 0) {
                MNN_ERROR("Invalid sparse weightSize: %d\n", weightSize);
                return nullptr;
            }
            if(weightPtr != nullptr) {
                result->weightFloat.set((float *)weightPtr, false);
            } else {
                result->weightFloat.reset(weightSize);
            }
            if (nullptr == result->weightFloat.get()) {
                return nullptr;
            }
            ::memset(result->weightFloat.get(), 0, static_cast<size_t>(weightSize) * sizeof(float));
            auto index = quan->index()->data();
            auto indexSize = quan->index()->size();
            if (nullptr == alpha_ptr || alpha_size != indexSize) {
                MNN_ERROR("The model is error, don't has alpha but has index\n");
                return nullptr;
            }
            for (uint32_t i=0; i<indexSize; ++i) {
                if (index[i] >= static_cast<uint32_t>(weightSize)) {
                    MNN_ERROR("Sparse weight index %u exceeds weightSize %d\n", index[i], weightSize);
                    return nullptr;
                }
                result->weightFloat.get()[index[i]] = alpha_ptr[i];
            }
        } // Otherwise needn't treat, just return result with quan info
        return result;
    }

    std::unique_ptr<MemoryLoader> originBuffer(new MemoryLoader((unsigned char*)buffer_ptr, buffer_size));
    if (1 == quan->type() && weightLength == 0) {
        buffer = IDSTDecoder::ReadQuanData_c(originBuffer.get(), &weightLength, result.get(), quan->shapeInt32(),
                                             quan->has_scaleInt(), forceInt8, forceFloat, weightPtr, allocWeight);
    }
    if (2 == quan->type()) {
        buffer = IDSTDecoder::ReadSparseQuanData_c(originBuffer.get(), &weightLength, alpha_ptr, alpha_size, result.get(), quan, forceInt8, forceFloat, weightPtr);
    }
    // read fp16 data
    if (3 == quan->type()) {
        if (useCachedMmap) {
            weightLength = buffer_size / sizeof(half_float::half);
            if(weightPtr != nullptr) {
                result->weightFloat.set((float *)weightPtr, false);
            } else {
                result->weightFloat.reset((int)weightLength);
            }
            return result;
        }
        weightLength = buffer_size / sizeof(half_float::half);
        if(weightPtr != nullptr) {
            result->weightFloat.set((float *)weightPtr, false);
        } else {
            result->weightFloat.reset((int)weightLength);
        }
        if (nullptr == result->weightFloat.get()) {
            MNN_PRINT("Alloc memory error for extract fp16 back to float\n");
            return nullptr;
        }
#if defined(__aarch64__) && defined(__AARCH64EL__)
        widenFp16Weights(reinterpret_cast<const uint8_t*>(buffer_ptr), result->weightFloat.get(), weightLength);
#else
        std::vector<int8_t> tempHalfWeight(buffer_size);
        ::memcpy(tempHalfWeight.data(), buffer_ptr, buffer_size);
        auto halfWeight = reinterpret_cast<half_float::half*>(tempHalfWeight.data());
        std::transform(halfWeight, halfWeight + weightLength, result->weightFloat.get(),
                       [](half_float::half h) { return float(h); });
#endif
        return result;
    }

    // weight int8 only
    if (4 == quan->type()) {
        weightLength = buffer_size;
        if(weightPtr != nullptr) {
            result->weight.set((int8_t *)weightPtr, false);
        } else {
            result->weight.reset((int)weightLength);
        }
        ::memcpy(result->weight.get(), buffer_ptr, weightLength);
    }

    bool oldType4 = (quan->type() == 4 && quan->aMin() == 0 && std::abs(quan->quantScale()) < 1e-6);
    result->asymmetric = quan->readType() != 0 || oldType4;
    if (!useCachedMmap) {
        if (result->weight.get() == nullptr) {
            if (nullptr == buffer) {
                MNN_PRINT("Alloc memory error for extract idst int8\n");
                return nullptr;
            }
            // Low-bit decoding may return a temporary buffer even when the caller supplied
            // weightPtr. Only the caller-owned buffer must be marked non-owning.
            if (buffer == weightPtr) {
                result->weight.set(buffer, false);
            } else {
                result->weight.set(buffer, (int)weightLength);
            }
        }
        applyQuantMetadata(result.get(), quan->aMin(), quan->has_scaleInt() ? 1.0f : quan->quantScale(), oldType4);
    }
    if (forceInt8) {
        return result;
    }
    if (!quan->has_scaleInt() || forceFloat) {
        // Back to float
        if(weightPtr != nullptr) {
            result->weightFloat.set((float *)weightPtr, false);
        } else {
            result->weightFloat.reset((int)weightLength);
        }
        if (nullptr == result->weightFloat.get()) {
            MNN_PRINT("Alloc memory error for extract idst int8/ Back to float\n");
            return nullptr;
        }
        int outputCount = 0;
        if (result->asymmetric) {
            outputCount = result->alphaSize / 2;
        } else {
            outputCount = result->alphaSize;
        }
        // forceFloat needs fp32 alpha; lazy-fill from alphaHalf if disk was fp16.
        auto alphaF = result->getAlphaFloat();
        int partWeightSize = (int)weightLength / outputCount;
        for (int o = 0; o < outputCount; ++o) {
            float min = 0.0f;
            float alpha = 0.0f;
            if (result->asymmetric) {
                min = alphaF[2 * o];
                alpha = alphaF[2 * o + 1];
            } else {
                alpha = alphaF[o];
            }
            auto dstW   = result->weightFloat.get() + o * partWeightSize;
            auto srcW   = result->weight.get() + o * partWeightSize;
            for (int v=0; v < partWeightSize; ++v) {
                dstW[v] = (float)srcW[v] * alpha + min;
            }
        }
        result->weight.release();
        result->alpha.release();
        result->alphaHalf.release();
    }
    return result;
}

const float* ConvolutionCommon::Int8Common::getAlphaFloat() {
    if (alpha.get() != nullptr) {
        return alpha.get();
    }
    if (alphaHalf.get() != nullptr) {
        alpha.reset(alphaSize);
        MNNFp16ToFp32(alphaHalf.get(), alpha.get(), static_cast<size_t>(alphaSize));
        return alpha.get();
    }
    return nullptr;
}

const int16_t* ConvolutionCommon::Int8Common::getAlphaHalf() {
    if (alphaHalf.get() != nullptr) {
        return alphaHalf.get();
    }
    if (alpha.get() != nullptr) {
        alphaHalf.reset(alphaSize);
        auto src = alpha.get();
        auto dst = alphaHalf.get();
        for (int i = 0; i < alphaSize; ++i) {
            half_float::half h(src[i]);
            ::memcpy(&dst[i], &h, sizeof(int16_t));
        }
        return alphaHalf.get();
    }
    return nullptr;
}

void ConvolutionCommon::getConvParameters(std::shared_ptr<Int8Common>* quanCommon, Backend* backend, const MNN::Op* op,
                                          const float** originWeight, int* originWeightSize) {
    auto conv2d = op->main_as_Convolution2D();
    *originWeight = nullptr;
    *originWeightSize = 0;
    if (nullptr != conv2d->quanParameter()) {
        bool forceFloat = conv2d->quanParameter()->index() != nullptr;
        *quanCommon = load(op, backend, forceFloat);
        if (!*quanCommon) {
            return;
        }
        *originWeight     = (*quanCommon)->weightFloat.get();
        *originWeightSize = (*quanCommon)->weightFloat.size();
    }
    if (*originWeight == nullptr && nullptr != conv2d->weight()) {
        // conv2d->weight() is null when the weight is supplied as a runtime
        // input tensor (e.g. the backprop / weight-as-input deconvolution from
        // _Deconv(weight, bias, input)). Leave originWeight null in that case
        // so callers can detect "no embedded weight" instead of dereferencing
        // a null flatbuffers vector.
        *originWeight = conv2d->weight()->data();
        *originWeightSize = conv2d->weight()->size();
    }
}

bool ConvolutionCommon::getConvInt8Parameters(const MNN::Op* op, std::shared_ptr<Int8Common>& quanCommon,
                                              Backend* backend, const int8_t*& weight, int& weightSize, float* scale,
                                              int32_t* bias, int ocUpHp) {
    // Compability for old quant model
    auto conv2d = op->main_as_Convolution2D();
    if (nullptr == conv2d || nullptr == conv2d->common()) {
        return false;
    }
    int outputCount = conv2d->common()->outputCount();
    if (outputCount <= 0 || ocUpHp < outputCount) {
        MNN_ERROR("ConvolutionCommon::getConvInt8Parameters: Invalid outputCount %d (ocUpHp %d)\n", outputCount,
                  ocUpHp);
        return false;
    }
    weightSize = 0;
    if (conv2d->quanParameter() && conv2d->quanParameter()->type() == QUANT_FP8_E4M3) {
        return false;
    }
    if (conv2d->symmetricQuan() && conv2d->symmetricQuan()->weight() != nullptr) {
        weight = conv2d->symmetricQuan()->weight()->data();
        weightSize = conv2d->symmetricQuan()->weight()->size();
    }
    if (conv2d->quanParameter() && (conv2d->quanParameter()->buffer() || conv2d->external())) { // int8 weight
        if (quanCommon.get() == nullptr) {
            quanCommon = ConvolutionCommon::load(op, backend, false, true);
        }
        if (quanCommon == nullptr) {
            MNN_ERROR("ConvolutionCommon::getConvInt8Parameters: Failed to load quantized weights!\n");
            return false;
        }
        weight = quanCommon->weight.get();
        weightSize = quanCommon->weight.size();
    }
    if (weight == nullptr) {
        MNN_ERROR("ConvolutionCommon::getConvInt8Parameters: No weight data!");
        return false;
    }
    bool weightAsy = false;
    if (quanCommon && quanCommon->asymmetric) {
        weightAsy = true;
    }

    if (conv2d->symmetricQuan() && conv2d->symmetricQuan()->bias() && conv2d->symmetricQuan()->scale()) {
        // Compability for old model
        if (conv2d->symmetricQuan()->bias()->size() < static_cast<uint32_t>(outputCount) ||
            conv2d->symmetricQuan()->scale()->size() < static_cast<uint32_t>(outputCount)) {
            MNN_ERROR("ConvolutionCommon::getConvInt8Parameters: Invalid symmetricQuan bias/scale size!\n");
            return false;
        }
        ::memcpy(bias, conv2d->symmetricQuan()->bias()->data(), outputCount * sizeof(int32_t));
        ::memcpy(scale, conv2d->symmetricQuan()->scale()->data(), outputCount * sizeof(float));
        return true;
    }
    if (conv2d->bias() && conv2d->bias()->size() > 0) {
        if (conv2d->bias()->size() < static_cast<uint32_t>(outputCount)) {
            MNN_ERROR("ConvolutionCommon::getConvInt8Parameters: Invalid bias size!\n");
            return false;
        }
        ::memcpy(bias, conv2d->bias()->data(), outputCount * sizeof(float));
    }
    if ((conv2d->quanParameter() && conv2d->quanParameter()->alpha()) ||
        (quanCommon && (quanCommon->alpha.get() || quanCommon->alphaHalf.get()))) {
        int quantCount;
        const float* alpha = nullptr;
        if (conv2d->quanParameter() && conv2d->quanParameter()->alpha()) {
            quantCount    = conv2d->quanParameter()->alpha()->size();
            alpha = conv2d->quanParameter()->alpha()->data();
        } else {
            // Forces the lazy fp32 fill when the disk form is fp16.
            alpha        = quanCommon->getAlphaFloat();
            quantCount   = quanCommon->alpha.size();
        }

        if (false == weightAsy) { // symmetric quant
            if (quantCount < 0 || quantCount > ocUpHp) {
                MNN_ERROR("ConvolutionCommon::getConvInt8Parameters: alpha size %d exceeds capacity %d\n", quantCount,
                          ocUpHp);
                return false;
            }
            ::memcpy(scale, alpha, quantCount * sizeof(float));
        } else if (true == weightAsy) { // asymmetric
            int scaleSize = quantCount / 2;
            if (quantCount < 0 || scaleSize > ocUpHp) {
                MNN_ERROR("ConvolutionCommon::getConvInt8Parameters: asymmetric alpha size %d exceeds capacity %d\n",
                          quantCount, ocUpHp);
                return false;
            }
            for (int i = 0; i < scaleSize; ++i) {
                scale[i] = alpha[2 * i + 1];
                scale[i + ocUpHp] = alpha[2 * i];
            }
        }
        return true;
    }
    MNN_ERROR("ConvolutionCommon::getConvInt8Parameters: No bias & scale data!");
    return false;
}

std::pair<int, int> ConvolutionCommon::convolutionPad(const Tensor *input, const Tensor *output,
                                                      const Convolution2DCommon *mCommon) {
    if (mCommon->padMode() == PadMode_SAME) {
        int kernelWidthSize  = (mCommon->kernelX() - 1) * mCommon->dilateX() + 1;
        int kernelHeightSize = (mCommon->kernelY() - 1) * mCommon->dilateY() + 1;

        int padNeededWidth  = (output->width() - 1) * mCommon->strideX() + kernelWidthSize - input->width();
        int padNeededHeight = (output->height() - 1) * mCommon->strideY() + kernelHeightSize - input->height();
        auto mPadX          = padNeededWidth / 2;
        auto mPadY          = padNeededHeight / 2;
        return std::make_pair(mPadX, mPadY);
    }
    auto mPadX = mCommon->padX();
    auto mPadY = mCommon->padY();
    if (nullptr != mCommon->pads() && mCommon->pads()->size() >= 2) {
        mPadX = mCommon->pads()->data()[1];
        mPadY = mCommon->pads()->data()[0];
    }
    return std::make_pair(mPadX, mPadY);
}

std::tuple<int, int, int, int> ConvolutionCommon::convolutionPadFull(const Tensor* input, const Tensor* output,
                                                         const Convolution2DCommon* common) {
    auto pad = convolutionPad(input, output, common);
    int iw = input->width();
    int ih = input->height();
    int ow = output->width();
    int oh = output->height();

    int right = (ow - 1) * common->strideX() + (common->kernelX() - 1) * common->dilateX() - pad.first;
    int padRight = 0;
    if (right >= iw) {
        padRight = right - iw + 1;
    }
    int bottom = (oh - 1) * common->strideY() + (common->kernelY() - 1) * common->dilateY() - pad.second;
    int padBottom = 0;
    if (bottom >= ih) {
        padBottom = bottom - ih + 1;
    }
    return std::make_tuple(pad.first, pad.second, padRight, padBottom);
}

std::pair<int, int> ConvolutionCommon::convolutionTransposePad(const Tensor *input, const Tensor *output,
                                                               const Convolution2DCommon *mCommon) {
    if (mCommon->padMode() == PadMode_SAME) {
        const int outputWidth  = output->width();
        const int outputHeight = output->height();

        const int kernelW = (mCommon->kernelX() - 1) * mCommon->dilateX() + 1;
        const int kernelH = (mCommon->kernelY() - 1) * mCommon->dilateY() + 1;
        const int outputWidthPadded = (input->width() - 1) * mCommon->strideX() + kernelW;
        const int outputHeightPadded = (input->height() - 1) * mCommon->strideY() + kernelH;

        const int padNeededWidth  = outputWidthPadded - outputWidth;
        const int padNeededHeight = outputHeightPadded - outputHeight;

        auto mPadX = padNeededWidth / 2;
        auto mPadY = padNeededHeight / 2;
        return std::make_pair(mPadX, mPadY);
    }
    auto mPadX = mCommon->padX();
    auto mPadY = mCommon->padY();
    if (nullptr != mCommon->pads() && mCommon->pads()->size() >= 2) {
        mPadY = mCommon->pads()->data()[0];
        mPadX = mCommon->pads()->data()[1];
    }
    return std::make_pair(mPadX, mPadY);
}

} // namespace MNN
