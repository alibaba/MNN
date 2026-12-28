#include "HexagonIndexedLinear.hpp"

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "HexagonBackend.hpp"
#include "HexagonConvolution.hpp"
#include "HexagonRuntime.hpp"
#include "MNN_generated.h"
#include "core/IndexedLinearCommon.hpp"
#include "core/MNNFileUtils.h"
#include "core/TensorUtils.hpp"
#include "htp_command.h"

namespace MNN {

static bool hasNonZeroBias(const float* bias, int size) {
    if (bias == nullptr || size <= 0) {
        return false;
    }
    for (int i = 0; i < size; ++i) {
        if (bias[i] != 0.0f) {
            return true;
        }
    }
    return false;
}

// ---- Reordered MoE expert weight cache ----
// Mirrors HexagonConvolution's HXW2 disk cache when EXTERNAL_WEIGHT_DIR (weightMemoryPath)
// is configured (e.g. llm `use_mmap`). Each IndexedLinear op writes its packed expert weight
// bank (and optional fp16 bias bank) once so warm loads pread straight into DSP rpcmem.
struct HexagonMoeWeightCacheHeader {
    uint32_t magic;
    uint32_t version;
    int32_t experts;
    int32_t inputChannels;
    int32_t outputChannels;
    int32_t groups;
    int32_t asymmetric;
    int32_t fuseSilu;
    int32_t hvxArch;
    int32_t bankStride;
    int32_t biasStride;
    int32_t hasBias;
    uint64_t weightBytes;
    uint64_t biasBytes;
};
static constexpr uint32_t kHexagonMoeWeightCacheMagic = 0x324D5848; // "HXM2"
static constexpr uint32_t kHexagonMoeWeightCacheVersion = 1;
// Must stay aligned with IL_MAX_EXPERTS / IL_MAX_CHANNELS / IL_MAX_ROWS in indexed_linear_ops.cc.
static constexpr int kHexagonIndexedLinearMaxExperts = 256;
static constexpr int kHexagonIndexedLinearMaxChannels = 2048;
static constexpr int kHexagonIndexedLinearMaxRows = 16384;

static std::string hexagonMoeWeightCachePath(const std::string& dir, const Op* op, int experts, int inputChannels,
                                             int outputChannels, int fuseSilu) {
    auto param = op->main_as_IndexedLinearParam();
    if (param == nullptr || param->linears() == nullptr || (int)param->linears()->size() != experts) {
        return std::string();
    }
    if (op->externalPath() == nullptr || op->externalPath()->size() == 0) {
        return std::string();
    }
    struct stat st;
    if (::stat(op->externalPath()->c_str(), &st) != 0) {
        return std::string();
    }
#if defined(__APPLE__)
    const long long mtimeSec = (long long)st.st_mtimespec.tv_sec;
    const long long mtimeNsec = (long long)st.st_mtimespec.tv_nsec;
#elif defined(__linux__) || defined(__ANDROID__)
    const long long mtimeSec = (long long)st.st_mtim.tv_sec;
    const long long mtimeNsec = (long long)st.st_mtim.tv_nsec;
#else
    const long long mtimeSec = (long long)st.st_mtime;
    const long long mtimeNsec = 0;
#endif
    std::string key = op->name() != nullptr ? op->name()->str() : std::string();
    key += "|" + op->externalPath()->str() + "|st:" + std::to_string((long long)st.st_size) + ":" +
           std::to_string((long long)st.st_ino) + ":" + std::to_string(mtimeSec) + ":" + std::to_string(mtimeNsec);
    key += "|" + std::to_string(experts) + "|" + std::to_string(inputChannels) + "x" + std::to_string(outputChannels) +
           "|s" + std::to_string(fuseSilu);
    uint64_t inlineBiasHash = 1469598103934665603ULL;
    for (auto linear : *param->linears()) {
        // Only cache externally stored weights + scales so distinct layers with inline weights/scales
        // and identical shapes/empty names can never alias the same cache file.
        auto quan = linear != nullptr ? linear->quanParameter() : nullptr;
        if (linear == nullptr || quan == nullptr || quan->buffer() != nullptr || linear->external() == nullptr ||
            linear->external()->size() < 3 || linear->external()->Get(1) <= 0 || linear->external()->Get(2) <= 0) {
            return std::string();
        }
        key += "|q:" + std::to_string(quan->type()) + ":" + std::to_string(quan->aMaxOrBits()) + ":" +
               std::to_string(quan->aMin()) + ":" + std::to_string((int)quan->scaleStorage());
        for (auto v : *linear->external()) {
            key += "|" + std::to_string(v);
        }
        if (linear->bias() != nullptr && linear->bias()->size() > 0) {
            const uint8_t* bp = reinterpret_cast<const uint8_t*>(linear->bias()->data());
            const size_t bn = linear->bias()->size() * sizeof(float);
            for (size_t bi = 0; bi < bn; ++bi) {
                inlineBiasHash ^= bp[bi];
                inlineBiasHash *= 1099511628211ULL;
            }
        }
    }
    key += "|bh:" + std::to_string(inlineBiasHash);
    char name[64];
    std::snprintf(name, sizeof(name), "hexagon_moe_%016zx.bin", std::hash<std::string>()(key));
    return MNNFilePathConcat(dir, name);
}

static bool preadExact(int fd, uint8_t* dst, uint64_t bytes, uint64_t offset) {
    uint64_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, dst + done, (size_t)(bytes - done), (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        done += (uint64_t)n;
    }
    return true;
}

static bool writeExact(int fd, const uint8_t* src, uint64_t bytes) {
    uint64_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::write(fd, src + done, (size_t)(bytes - done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        done += (uint64_t)n;
    }
    return true;
}

static bool hexagonMoeWeightCacheRead(const std::string& path, HexagonMoeWeightCacheHeader& header, int experts,
                                      int inputChannels, int outputChannels, int fuseSilu, int hvxArch,
                                      BufferAllocator* alloc, MemChunk& weightsChunk, MemChunk& biasChunk) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    const int icP = inputChannels / 32;
    const int ocP = UP_DIV(outputChannels, 32);
    const int expectBiasStride = ocP * 32 * (int)sizeof(int16_t) + 64;
    bool ok = preadExact(fd, reinterpret_cast<uint8_t*>(&header), sizeof(header), 0) &&
              header.magic == kHexagonMoeWeightCacheMagic && header.version == kHexagonMoeWeightCacheVersion &&
              header.hvxArch == hvxArch && header.experts == experts && header.inputChannels == inputChannels &&
              header.outputChannels == outputChannels && header.fuseSilu == fuseSilu && header.groups > 1 &&
              (inputChannels % header.groups) == 0 && (icP % header.groups) == 0 &&
              (header.asymmetric == 0 || header.asymmetric == 1) && (header.hasBias == 0 || header.hasBias == 1);
    if (ok) {
        const uint64_t expectBankStride = (uint64_t)icP * ocP * 512 + (uint64_t)ocP * header.groups * 128;
        const uint64_t expectWeightBytes = (uint64_t)experts * expectBankStride;
        const uint64_t expectBiasBytes = header.hasBias ? (uint64_t)experts * expectBiasStride : 0;
        ok = expectBankStride <= (uint64_t)INT_MAX && expectWeightBytes <= (uint64_t)INT_MAX &&
             expectBiasBytes <= (uint64_t)INT_MAX && (uint64_t)header.bankStride == expectBankStride &&
             header.biasStride == expectBiasStride && header.weightBytes == expectWeightBytes &&
             header.biasBytes == expectBiasBytes;
    }
    if (ok) {
        struct stat st;
        ok = ::fstat(fd, &st) == 0 && (uint64_t)st.st_size == sizeof(header) + header.weightBytes + header.biasBytes;
    }
    if (ok) {
        weightsChunk = alloc->alloc((size_t)header.weightBytes);
        ok = weightsChunk.first != nullptr;
        if (ok) {
            uint8_t* wDst = HexagonBackend::getPtr(weightsChunk);
            ok = wDst != nullptr && preadExact(fd, wDst, header.weightBytes, sizeof(header));
        }
        if (ok && header.hasBias) {
            biasChunk = alloc->alloc((size_t)header.biasBytes);
            ok = biasChunk.first != nullptr;
            if (ok) {
                uint8_t* bDst = HexagonBackend::getPtr(biasChunk);
                ok = bDst != nullptr && preadExact(fd, bDst, header.biasBytes, sizeof(header) + header.weightBytes);
            }
        }
        if (!ok) {
            if (biasChunk.first != nullptr) {
                alloc->free(biasChunk);
                biasChunk = MemChunk();
            }
            if (weightsChunk.first != nullptr) {
                alloc->free(weightsChunk);
                weightsChunk = MemChunk();
            }
        }
    }
    ::close(fd);
    return ok;
}

static void hexagonMoeWeightCacheWrite(const std::string& path, const HexagonMoeWeightCacheHeader& header,
                                       const void* weightData, const void* biasData) {
    static std::atomic<uint64_t> tmpSeq{0};
    const uint64_t seq = tmpSeq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp =
        path + ".tmp." + std::to_string((long)::getpid()) + "." + std::to_string((unsigned long long)seq);
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) {
        return;
    }
    bool ok = writeExact(fd, reinterpret_cast<const uint8_t*>(&header), sizeof(header)) &&
              writeExact(fd, reinterpret_cast<const uint8_t*>(weightData), header.weightBytes);
    if (ok && header.hasBias && biasData != nullptr && header.biasBytes > 0) {
        ok = writeExact(fd, reinterpret_cast<const uint8_t*>(biasData), header.biasBytes);
    }
    // Flush data blocks before atomic rename so a power cut cannot leave a header-valid zero-filled file.
    ok = ok && ::fsync(fd) == 0;
    ok = (::close(fd) == 0) && ok;
    if (!ok || ::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
    }
}

struct HexagonIndexedLinear::Resource {
    BufferAllocator* allocator = nullptr;
    MemChunk weights;
    MemChunk bias;
    bool hasBias = false;
    int experts = 0;
    int inputChannels = 0;
    int outputChannels = 0;
    int groups = 1;
    int groupSize = 1;
    int weightStride = 0;
    int inputMode = 0;
    int fuseSilu = 0;
    int asymmetric = 0;
    int routeWeight = 0;
    float routeEps = 0.0f;
    float routeScale = 1.0f;

    ~Resource() {
        if (allocator == nullptr) {
            return;
        }
        if (weights.first != nullptr) {
            allocator->free(weights);
        }
        if (bias.first != nullptr) {
            allocator->free(bias);
        }
    }
};

HexagonIndexedLinear::HexagonIndexedLinear(Backend* backend, std::shared_ptr<Resource> resource)
    : HexagonExecution(backend), mResource(std::move(resource)) {}

HexagonIndexedLinear::~HexagonIndexedLinear() = default;

HexagonIndexedLinear* HexagonIndexedLinear::create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                                   const std::vector<Tensor*>& outputs) {
    if (op == nullptr || op->type() != OpType_IndexedLinear || outputs.size() != 1) {
        return nullptr;
    }
    auto param = op->main_as_IndexedLinearParam();
    if (param == nullptr) {
        return nullptr;
    }
    // routeWeight 2 folds the routing normalization and the weighted sum over the
    // selected experts into this op; 1 (per-route weights) and 3 (softmax) stay on CPU.
    const int routeWeight = param->routeWeight();
    if (routeWeight != 0 && routeWeight != 2) {
        return nullptr;
    }
    if ((int)inputs.size() != (routeWeight ? 3 : 2)) {
        return nullptr;
    }
    if (inputs[0] == nullptr || inputs[1] == nullptr || outputs[0] == nullptr) {
        return nullptr;
    }
    if (routeWeight && (inputs[2] == nullptr || param->inputMode() != 1 || param->fusedActivation() != -1)) {
        return nullptr;
    }
    // Hexagon tags tensors as 32-bit placeholders; the real element width comes
    // from getBytes (float -> 2 for fp16 storage).
    if (inputs[1]->getType().code != halide_type_int || inputs[1]->getType().bits != 32) {
        return nullptr;
    }
    if (inputs[0]->getType().code != halide_type_float || outputs[0]->getType().code != halide_type_float ||
        HexagonBackend::getBytes(inputs[0]) != 2 || HexagonBackend::getBytes(outputs[0]) != 2) {
        return nullptr;
    }
    if (routeWeight && (inputs[2]->getType().code != halide_type_float || HexagonBackend::getBytes(inputs[2]) != 2)) {
        return nullptr;
    }
    const int fused = param->fusedActivation();
    if (fused != -1 && fused != UnaryOpOperation_SILU) {
        return nullptr;
    }
    int experts = 0, inputChannels = 0, outputChannels = 0;
    if (!IndexedLinearCommon::dimensions(op, experts, inputChannels, outputChannels)) {
        return nullptr;
    }
    if (experts <= 0 || experts > kHexagonIndexedLinearMaxExperts || inputChannels <= 0 ||
        inputChannels > kHexagonIndexedLinearMaxChannels || outputChannels <= 0 ||
        outputChannels > kHexagonIndexedLinearMaxChannels) {
        return nullptr;
    }
    if (fused == UnaryOpOperation_SILU && (outputChannels % 2) != 0) {
        return nullptr;
    }
    // IndexedLinear DSP kernels currently target v79+ (8 Elite / 8 Elite Gen 5),
    // and the pack-64 activation staging requires whole 64-channel input packs.
    const auto runtime = static_cast<const HexagonRuntime*>(backend->getRuntime());
    if (runtime == nullptr || runtime->info().hvxArch < 79 || (inputChannels % 64) != 0 ||
        (runtime->info().capabilities & DSP_CAP_INDEXED_LINEAR) == 0) {
        return nullptr;
    }
    auto hexBackend = static_cast<HexagonBackend*>(backend);
    auto bufferAlloc = hexBackend->getAllocator(2);
    if (bufferAlloc == nullptr) {
        return nullptr;
    }
    std::shared_ptr<Resource> res(new Resource);
    res->allocator = bufferAlloc;
    res->experts = experts;
    res->inputChannels = inputChannels;
    res->outputChannels = outputChannels;
    res->inputMode = param->inputMode();
    res->fuseSilu = (fused == UnaryOpOperation_SILU) ? 1 : 0;
    res->routeWeight = routeWeight;
    res->routeEps = param->routeEps();
    res->routeScale = param->routeScale();
    // Packing must happen here: the op pointer handed to create is only valid
    // until the caller finishes, and deferred packing dereferences a stale
    // FlatBuffer (external weights are rebuilt into a temporary buffer).
    auto execution = new HexagonIndexedLinear(backend, res);
    if (execution->pack(op) != NO_ERROR) {
        delete execution;
        return nullptr;
    }
    // The routing ids and the per-route activation rows are only meaningful in
    // their exact layout; mark them after validation/packing succeeds so a rejected
    // op never mutates shared graph tensors before CPU fallback.
    for (auto tensor : inputs) {
        TensorUtils::setTensorSupportPack(tensor, false);
    }
    if (!routeWeight) {
        for (auto tensor : outputs) {
            TensorUtils::setTensorSupportPack(tensor, false);
        }
    }
    return execution;
}

ErrorCode HexagonIndexedLinear::pack(const Op* op) {
    auto& res = *mResource;
    auto hexBackend = static_cast<HexagonBackend*>(backend());
    const auto runtime = static_cast<const HexagonRuntime*>(backend()->getRuntime());
    const int experts = res.experts;
    const int inputChannels = res.inputChannels;
    const int outputChannels = res.outputChannels;
    const int hvxArch = runtime != nullptr ? runtime->info().hvxArch : 0;

    std::string weightCachePath;
    if (runtime != nullptr && !runtime->hint().weightMemoryPath.empty()) {
        weightCachePath = hexagonMoeWeightCachePath(runtime->hint().weightMemoryPath, op, experts, inputChannels,
                                                    outputChannels, res.fuseSilu);
        HexagonMoeWeightCacheHeader header;
        MemChunk cachedWeights;
        MemChunk cachedBias;
        if (!weightCachePath.empty() &&
            hexagonMoeWeightCacheRead(weightCachePath, header, experts, inputChannels, outputChannels, res.fuseSilu,
                                      hvxArch, res.allocator, cachedWeights, cachedBias)) {
            res.groups = header.groups;
            res.groupSize = inputChannels / header.groups;
            res.weightStride = header.bankStride;
            res.asymmetric = header.asymmetric;
            res.weights = cachedWeights;
            res.hasBias = header.hasBias != 0;
            if (res.hasBias) {
                res.bias = cachedBias;
            }
            hexBackend->markHostInput(res.weights, (int)header.weightBytes);
            if (res.hasBias) {
                hexBackend->markHostInput(res.bias, (int)header.biasBytes);
            }
            return NO_ERROR;
        }
    }

    int groups = 0;
    bool asymmetric = false;
    int bankStride = 0;
    int biasStride = 0;
    uint8_t* weightPtr = nullptr;
    std::vector<std::vector<float>> nonZeroBiases(experts);

    auto loadAndValidate = [&](int e, std::shared_ptr<ConvolutionCommon::Int8Common>& data, std::vector<float>& bias,
                               int& bankGroups) -> bool {
        data = IndexedLinearCommon::loadLinear(op, e, nullptr);
        if (!data || data->weightFloat.get() != nullptr || !data->canUseInt4 || data->weight.get() == nullptr) {
            return false;
        }
        if (!IndexedLinearCommon::loadBias(op, e, bias) || (int)bias.size() != outputChannels) {
            return false;
        }
        const float* sourceAlpha = data->getAlphaFloat();
        if (sourceAlpha == nullptr || data->alphaSize <= 0) {
            return false;
        }
        const int alphaComponents = data->asymmetric ? 2 : 1;
        bankGroups = data->alphaSize / (outputChannels * alphaComponents);
        if (bankGroups <= 1 || inputChannels % bankGroups != 0 ||
            data->alphaSize != outputChannels * bankGroups * alphaComponents) {
            return false;
        }
        const size_t rawBytesNeeded = (size_t)outputChannels * UP_DIV(inputChannels, 2);
        return data->weight.size() >= rawBytesNeeded;
    };

    // Expert 0 runs on the calling thread to discover layout metadata and allocate the
    // single contiguous rpcmem weight bank (rpcmem/fastrpc_mmap stay single-threaded).
    {
        std::shared_ptr<ConvolutionCommon::Int8Common> data0;
        std::vector<float> bias0;
        int bankGroups0 = 0;
        if (!loadAndValidate(0, data0, bias0, bankGroups0)) {
            return NOT_SUPPORT;
        }
        groups = bankGroups0;
        asymmetric = data0->asymmetric;
        const int icP = inputChannels / 32;
        const int ocP = UP_DIV(outputChannels, 32);
        // The GEMVs cut each scale block into 32-wide activation slices, so a
        // block has to span whole k tiles.
        if (icP % groups != 0) {
            return NOT_SUPPORT;
        }
        // vrmpy layout: 512 B of int4 tiles per (oc tile, k tile), then one
        // 128 B scale/qbias entry per (oc tile, block).
        const uint64_t bankStride64 = (uint64_t)icP * ocP * 512 + (uint64_t)ocP * groups * 128;
        const uint64_t totalWeightBytes64 = (uint64_t)experts * bankStride64;
        if (bankStride64 > (uint64_t)INT_MAX || totalWeightBytes64 > (uint64_t)INT_MAX) {
            return NOT_SUPPORT;
        }
        bankStride = (int)bankStride64;
        biasStride = ocP * 32 * (int)sizeof(int16_t) + 64;
        res.groups = groups;
        res.groupSize = inputChannels / groups;
        res.weightStride = bankStride;
        res.asymmetric = asymmetric ? 1 : 0;
        res.weights = res.allocator->alloc((size_t)totalWeightBytes64);
        if (res.weights.first == nullptr) {
            return OUT_OF_MEMORY;
        }
        weightPtr = HexagonBackend::getPtr(res.weights);
        if (weightPtr == nullptr) {
            return OUT_OF_MEMORY;
        }
        if (!HexagonReorderInt4WeightForVrmpyGemv(
                weightPtr, bankStride, reinterpret_cast<const uint8_t*>(data0->weight.get()), data0->getAlphaFloat(),
                inputChannels, outputChannels, groups, asymmetric, nullptr)) {
            return NOT_SUPPORT;
        }
        if (hasNonZeroBias(bias0.data(), outputChannels)) {
            nonZeroBiases[0] = std::move(bias0);
        }
    }

    if (experts > 1) {
        std::atomic<bool> failed{false};
        auto packExpertRange = [&](int begin, int end) {
            for (int idx = begin; idx < end; ++idx) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const int e = idx + 1;
                std::shared_ptr<ConvolutionCommon::Int8Common> data;
                std::vector<float> bias;
                int bankGroups = 0;
                if (!loadAndValidate(e, data, bias, bankGroups) || bankGroups != groups ||
                    data->asymmetric != asymmetric) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                if (!HexagonReorderInt4WeightForVrmpyGemv(weightPtr + (size_t)e * bankStride, bankStride,
                                                          reinterpret_cast<const uint8_t*>(data->weight.get()),
                                                          data->getAlphaFloat(), inputChannels, outputChannels, groups,
                                                          asymmetric, nullptr)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                if (hasNonZeroBias(bias.data(), outputChannels)) {
                    nonZeroBiases[e] = std::move(bias);
                }
            }
        };
        if (runtime != nullptr) {
            runtime->parallelFor(experts - 1, 1, packExpertRange);
        } else {
            packExpertRange(0, experts - 1);
        }
        if (failed.load(std::memory_order_relaxed)) {
            return NOT_SUPPORT;
        }
    }

    bool anyBias = false;
    for (int e = 0; e < experts; ++e) {
        if (!nonZeroBiases[e].empty()) {
            anyBias = true;
            break;
        }
    }
    int16_t* biasPtr = nullptr;
    if (anyBias) {
        res.bias = res.allocator->alloc((size_t)experts * biasStride);
        if (res.bias.first == nullptr) {
            return OUT_OF_MEMORY;
        }
        auto biasRaw = HexagonBackend::getPtr(res.bias);
        if (biasRaw == nullptr) {
            return OUT_OF_MEMORY;
        }
        biasPtr = reinterpret_cast<int16_t*>(biasRaw);
        ::memset(biasPtr, 0, (size_t)experts * biasStride);
        res.hasBias = true;
        for (int e = 0; e < experts; ++e) {
            if (!nonZeroBiases[e].empty()) {
                HexagonBackend::fp32ToFp16(nonZeroBiases[e].data(), biasPtr + (size_t)e * (biasStride / 2),
                                           outputChannels);
            }
        }
    }

    const uint64_t totalWeightBytes = (uint64_t)experts * bankStride;
    const uint64_t totalBiasBytes = res.hasBias ? (uint64_t)experts * biasStride : 0;
    hexBackend->markHostInput(res.weights, (int)totalWeightBytes);
    if (res.hasBias) {
        hexBackend->markHostInput(res.bias, (int)totalBiasBytes);
    }
    if (!weightCachePath.empty()) {
        HexagonMoeWeightCacheHeader header;
        ::memset(&header, 0, sizeof(header));
        header.magic = kHexagonMoeWeightCacheMagic;
        header.version = kHexagonMoeWeightCacheVersion;
        header.experts = experts;
        header.inputChannels = inputChannels;
        header.outputChannels = outputChannels;
        header.groups = groups;
        header.asymmetric = asymmetric ? 1 : 0;
        header.fuseSilu = res.fuseSilu;
        header.hvxArch = hvxArch;
        header.bankStride = bankStride;
        header.biasStride = biasStride;
        header.hasBias = res.hasBias ? 1 : 0;
        header.weightBytes = totalWeightBytes;
        header.biasBytes = totalBiasBytes;
        hexagonMoeWeightCacheWrite(weightCachePath, header, weightPtr, biasPtr);
    }
    return NO_ERROR;
}

ErrorCode HexagonIndexedLinear::onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                           std::vector<HexagonCommand>& dst) {
    if (mResource == nullptr || outputs.size() != 1) {
        return NOT_SUPPORT;
    }
    const auto& res = *mResource;
    if ((int)inputs.size() != (res.routeWeight ? 3 : 2)) {
        return NOT_SUPPORT;
    }
    auto input = inputs[0];
    auto ids = inputs[1];
    auto output = outputs[0];
    if (input == nullptr || ids == nullptr || output == nullptr ||
        TensorUtils::getDescribe(ids)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
        return NOT_SUPPORT;
    }
    const int rows = ids->elementSize();
    if (rows <= 0) {
        return NO_ERROR;
    }
    if (rows > kHexagonIndexedLinearMaxRows) {
        return NOT_SUPPORT;
    }
    // inputMode 0 shares one activation across a token's routes, so a row's
    // input index is row/topk. inputMode 1 has one activation per route and the
    // row index is used directly, so topk is unused there.
    int topk = 1;
    if (res.inputMode == 0) {
        if (input->elementSize() % res.inputChannels != 0) {
            return NOT_SUPPORT;
        }
        const int tokens = input->elementSize() / res.inputChannels;
        if (tokens <= 0 || rows % tokens != 0) {
            return NOT_SUPPORT;
        }
        topk = rows / tokens;
    } else {
        if ((int64_t)input->elementSize() != (int64_t)rows * res.inputChannels) {
            return NOT_SUPPORT;
        }
        if (ids->dimensions() == 2) {
            topk = ids->length(1);
        }
    }
    if (topk <= 0 || rows % topk != 0) {
        return NOT_SUPPORT;
    }
    const int tokens = rows / topk;
    const int srcPacked = TensorUtils::getDescribe(input)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ? 1 : 0;
    if (srcPacked != 0 && (res.inputMode != 0 || input->dimensions() < 2 || input->length(1) != res.inputChannels)) {
        return NOT_SUPPORT;
    }
    const int outCols = res.fuseSilu ? (res.outputChannels / 2) : res.outputChannels;
    if (!res.routeWeight) {
        if (TensorUtils::getDescribe(output)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ||
            (int64_t)output->elementSize() != (int64_t)rows * outCols) {
            return NOT_SUPPORT;
        }
    } else {
        if (TensorUtils::getDescribe(output)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 || output->dimensions() < 2 ||
            output->length(1) != res.outputChannels ||
            (int64_t)output->elementSize() != (int64_t)tokens * res.outputChannels) {
            return NOT_SUPPORT;
        }
    }

    auto inputDev = HexagonBackend::getDevicePtr(input);
    auto idsDev = HexagonBackend::getDevicePtr(ids);
    auto weightDev = HexagonBackend::getDevicePtr(res.weights);
    std::pair<int, int> biasDev = res.hasBias ? HexagonBackend::getDevicePtr(res.bias) : std::make_pair(-1, 0);
    auto outputDev = HexagonBackend::getDevicePtr(output);

    struct IndexedLinearCmdParam {
        int32_t rows, inC, outC, experts, topk, inputMode, groups, groupSize, weightStride, fuseSilu, asymmetric;
        int32_t routeWeight;
        float routeEps, routeScale;
        int32_t srcPacked;
    } __attribute__((packed));
    IndexedLinearCmdParam params;
    ::memset(&params, 0, sizeof(params));
    params.rows = rows;
    params.inC = res.inputChannels;
    params.outC = res.outputChannels;
    params.experts = res.experts;
    params.topk = topk;
    params.inputMode = res.inputMode;
    params.groups = res.groups;
    params.groupSize = res.groupSize;
    params.weightStride = res.weightStride;
    params.fuseSilu = res.fuseSilu;
    params.asymmetric = res.asymmetric;
    params.routeWeight = res.routeWeight;
    params.routeEps = res.routeEps;
    params.routeScale = res.routeScale;
    // The graph hands the shared activation over as NC4HW4 (pack-64) while the
    // per-route activation of inputMode 1 stays row-major; the gather reads both.
    params.srcPacked = srcPacked;

    std::vector<std::pair<int, int>> inputFds = {inputDev, idsDev, weightDev, biasDev};
    std::vector<std::pair<int, int>> outputFds = {outputDev};
    if (res.routeWeight) {
        auto probs = inputs[2];
        if (probs == nullptr || probs->elementSize() != tokens * res.experts ||
            TensorUtils::getDescribe(probs)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
            return NOT_SUPPORT;
        }
        inputFds.emplace_back(HexagonBackend::getDevicePtr(probs));
    }

    dst.emplace_back();
    dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_INDEXED_LINEAR_FP16, &params, sizeof(params),
                     inputFds, outputFds, inputs, outputs);
    return NO_ERROR;
}

bool HexagonIndexedLinear::onClone(Backend* bn, const Op* op, Execution** dst) {
    (void)op;
    if (!mValid || mResource == nullptr) {
        return false;
    }
    if (dst == nullptr) {
        return true;
    }
    if (!canCloneTo(bn, true)) {
        return false;
    }
    *dst = new HexagonIndexedLinear(bn, mResource);
    return true;
}

} // namespace MNN

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
