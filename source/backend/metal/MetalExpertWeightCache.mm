//
//  MetalExpertWeightCache.mm
//  MNN
//
//  Created by MNN on 2026/11/26.
//  Copyright © 2018, Alibaba Group Holding Limited
//
//  Expert slots of one model domain. Every slot is one Shared buffer the CPU packs into directly,
//  so the cache needs no upload staging.

#if defined(MNN_EXPERT_STREAMING)

#import "backend/metal/MetalExpertWeightCache.hpp"
#import "backend/metal/MetalBackend.hpp"
#import "backend/metal/MNNMetalContext.h"
#include "core/OffloadWeights.hpp"
#include <MNN/MNNDefine.h>
#include <algorithm>
#include <climits>
#include <cstring>
#include <mutex>
#include <set>
#include <vector>

#if MNN_METAL_ENABLED

namespace MNN {
namespace {

namespace record_meta {
constexpr size_t kFieldBytes = 8;
constexpr size_t kFieldCount = 13;
constexpr int64_t kFormatVersion = 1;

inline void put(std::vector<uint8_t>& out, int64_t value) {
    for (size_t i = 0; i < kFieldBytes; ++i) {
        out.push_back(uint8_t(uint64_t(value) >> (i * 8)));
    }
}
inline bool take(const std::vector<uint8_t>& meta, size_t& at, int64_t& value) {
    if (at + kFieldBytes > meta.size()) {
        return false;
    }
    value = 0;
    for (size_t i = 0; i < kFieldBytes; ++i) {
        value |= int64_t(meta[at + i]) << (i * 8);
    }
    at += kFieldBytes;
    return true;
}
} // namespace record_meta

inline void metalPackRecordMeta(const IndexedLinearPackedLayout& layout, uint64_t segmentsHash,
                                std::vector<uint8_t>& out) {
    out.clear();
    out.reserve(record_meta::kFieldCount * record_meta::kFieldBytes);
    record_meta::put(out, record_meta::kFormatVersion);
    record_meta::put(out, layout.inputChannels);
    record_meta::put(out, layout.outputChannels);
    record_meta::put(out, layout.bits);
    record_meta::put(out, layout.blockCount);
    record_meta::put(out, layout.blockSize);
    record_meta::put(out, layout.weightStride);
    record_meta::put(out, layout.scaleBytes());
    record_meta::put(out, layout.biasBytes());
    record_meta::put(out, layout.fp16 ? 1 : 0);
    record_meta::put(out, layout.fuseSwiGLU ? 1 : 0);
    // Keep the v1 quantization flag in the serialized record.
    record_meta::put(out, layout.bits != 0 ? 1 : 0);
    record_meta::put(out, int64_t(segmentsHash));
}

// A blob of any other length or version was not written by this Metal packer.
inline bool metalUnpackRecordMeta(const std::vector<uint8_t>& meta, IndexedLinearPackedLayout& layout,
                                  uint64_t& segmentsHash) {
    using namespace record_meta;
    if (meta.size() != kFieldCount * kFieldBytes) {
        return false;
    }
    size_t at = 0;
    int64_t version = 0, inputChannels = 0, outputChannels = 0, bits = 0, blockCount = 0, blockSize = 0;
    int64_t weightStride = 0, scaleBytes = 0, biasBytes = 0, fp16 = 0, fuseSwiGLU = 0, quantized = 0, hash = 0;
    if (!take(meta, at, version) || version != kFormatVersion || !take(meta, at, inputChannels) ||
        !take(meta, at, outputChannels) || !take(meta, at, bits) || !take(meta, at, blockCount) ||
        !take(meta, at, blockSize) || !take(meta, at, weightStride) || !take(meta, at, scaleBytes) ||
        !take(meta, at, biasBytes) || !take(meta, at, fp16) || !take(meta, at, fuseSwiGLU) ||
        !take(meta, at, quantized) || !take(meta, at, hash) || at != meta.size()) {
        return false;
    }
    if (inputChannels < INT_MIN || inputChannels > INT_MAX || outputChannels < INT_MIN || outputChannels > INT_MAX ||
        bits < INT_MIN || bits > INT_MAX || blockCount < INT_MIN || blockCount > INT_MAX ||
        blockSize < INT_MIN || blockSize > INT_MAX || weightStride < INT_MIN || weightStride > INT_MAX ||
        scaleBytes < INT_MIN || scaleBytes > INT_MAX || biasBytes < INT_MIN || biasBytes > INT_MAX ||
        (fp16 != 0 && fp16 != 1) || (fuseSwiGLU != 0 && fuseSwiGLU != 1) || quantized != (bits != 0 ? 1 : 0)) {
        return false;
    }
    layout.inputChannels = int(inputChannels);
    layout.outputChannels = int(outputChannels);
    layout.bits = int(bits);
    layout.blockCount = int(blockCount);
    layout.blockSize = int(blockSize);
    layout.weightStride = int(weightStride);
    layout.fp16 = fp16 != 0;
    layout.fuseSwiGLU = fuseSwiGLU != 0;
    segmentsHash = uint64_t(hash);
    return weightStride > 0 && outputChannels > 0 && blockCount > 0 && outputChannels * blockCount <= INT_MAX &&
           scaleBytes == layout.scaleBytes() && biasBytes == layout.biasBytes();
}

// Metal rounds a buffer length up to pages; 16 KB is the largest page size on Apple devices.
const int64_t kSlotPage = 16 * 1024;
const int64_t kPayloadAlign = 64;

int64_t alignTo(int64_t bytes, int64_t alignment) {
    return (bytes + alignment - 1) / alignment * alignment;
}

typedef IndexedLinearCommon::ExpertBankSource ExpertBankSource;
} // namespace

void MetalExpertWeightCache::SlotLayout::init(int64_t weightBytes, int64_t scaleBytes, int64_t biasBytes) {
    scaleOffset = alignTo(weightBytes, kPayloadAlign);
    biasOffset = scaleOffset + alignTo(scaleBytes, kPayloadAlign);
    bytes = biasOffset + alignTo(biasBytes, kPayloadAlign);
}

std::shared_ptr<MetalExpertWeightCache> MetalExpertWeightCache::create(void* context, bool fp16, const SlotSpec& spec,
    const ExpertStreamingConfig& config, std::unique_ptr<ExpertWeightReader> reader, ErrorCode& status) {
    status = NO_ERROR;
    auto device = [(__bridge MNNMetalContext*)context device];
    if (spec.weightBytes <= 0 || spec.scaleBytes <= 0 || spec.biasBytes <= 0) {
        status = INVALID_VALUE;
        return nullptr;
    }
    SlotLayout largeLayout, smallLayout;
    largeLayout.init(spec.weightBytes, spec.scaleBytes, spec.biasBytes);
    if (largeLayout.bytes > device.maxBufferLength) {
        status = INVALID_VALUE;
        return nullptr;
    }
    const int64_t pageBytes = alignTo(largeLayout.bytes, kSlotPage);
    const int64_t smallWeightBytes = spec.weightBytes / 2;
    const int64_t smallScaleBytes = spec.scaleBytes / 2;
    smallLayout.init(smallWeightBytes, smallScaleBytes, spec.biasBytes);
    const int64_t smallPageBytes = alignTo(smallLayout.bytes, kSlotPage);
    const int64_t avail = std::max<int64_t>(0, config.budgetBytes);
    // One complete expert is the minimum working set. Never exceed the configured budget.
    constexpr int64_t kPrefillBytes = 512LL << 20;
    const int64_t prefillBytes = std::min(avail, std::max(kPrefillBytes, pageBytes));
    const int64_t pairBytes = pageBytes + smallPageBytes;
    // Keep slot numbering stable across phases. If a pair won't fit, both banks reuse large slots.
    const bool useSplit = spec.fuseSwiGLU && smallWeightBytes > 0 && smallScaleBytes > 0 &&
                          smallPageBytes < pageBytes && pairBytes <= prefillBytes && avail >= 2 * pairBytes;
    auto capacity = [&](int64_t bytes) -> std::pair<int64_t, int64_t> {
        if (!useSplit) {
            return {bytes / pageBytes, 0};
        }
        const int64_t pairs = bytes / pairBytes;
        const int64_t rem = bytes % pairBytes;
        return {pairs, pairs + (rem >= smallPageBytes)};
    };
    const auto full = capacity(avail);
    const int64_t largeCount = full.first;
    const int64_t smallCount = full.second;
    const int64_t totalCount = largeCount + smallCount;
    if (largeCount < 1 || totalCount > INT_MAX) {
        status = OUT_OF_MEMORY;
        return nullptr;
    }
    auto cache = std::shared_ptr<MetalExpertWeightCache>(new MetalExpertWeightCache(std::move(reader), config.ioThreads));
    cache->mDevice = device;
    cache->mFp16 = fp16;
    cache->mLargeLayout = largeLayout;
    cache->mSmallLayout = smallLayout;
    cache->mBuffers.resize(totalCount);
    const auto prefill = capacity(prefillBytes);
    cache->mPrefillLarge = (int)prefill.first;
    cache->mPrefillSmall = (int)prefill.second;
    cache->scheduler.configureSlots((int)largeCount, (int)smallCount,
                                    {spec.weightBytes, spec.scaleBytes, spec.biasBytes},
                                    {smallWeightBytes, smallScaleBytes, spec.biasBytes}, cache.get());
    // Reserve the base pool up front. Decode-only slots get backing on their first miss.
    for (int i = 0; i < cache->mPrefillLarge + cache->mPrefillSmall; ++i) {
        const int slot = i < cache->mPrefillLarge ? i : (int)largeCount + (i - cache->mPrefillLarge);
        ExpertScheduler::SlotStorage storage{};
        if (!cache->allocateSlot(slot, storage)) {
            status = OUT_OF_MEMORY;
            return nullptr;
        }
        cache->scheduler.setSlotStorage(slot, storage);
    }
    return cache;
}

bool MetalExpertWeightCache::allocateSlot(int slot, ExpertScheduler::SlotStorage& storage) {
    const auto& layout = slotLayout(slot);
    auto& buffer = mBuffers[slot];
    buffer = [mDevice newBufferWithLength:layout.bytes options:MTLResourceStorageModeShared];
    if (nil == buffer) {
        return false;
    }
    auto base = static_cast<uint8_t*>(buffer.contents);
    storage = {base, base + layout.scaleOffset, base + layout.biasOffset};
    return true;
}

bool MetalExpertWeightCache::matches(void* context, bool fp16) const {
    return fp16 == mFp16 && [(__bridge MNNMetalContext*)context device] == mDevice;
}

bool MetalExpertWeightCache::registerBank(const Bank& bank) {
    std::lock_guard<std::mutex> lock(scheduler.mutex);
    const auto& layout = bank.layout;
    if (!scheduler.addBankLocked(*bank.record, {layout.weightStride, layout.scaleBytes(), layout.biasBytes()})) {
        return false;
    }
    mBanks.push_back(bank);
    return true;
}

int MetalExpertWeightCache::findBank(const std::string& name, IndexedLinearPackedLayout& layout, int& downBank) const {
    std::lock_guard<std::mutex> lock(scheduler.mutex);
    for (int index = 0; index < (int)mBanks.size(); ++index) {
        if (mBanks[index].record->name == name) {
            layout = mBanks[index].layout;
            downBank = mBanks[index].downBank;
            return index;
        }
    }
    return -1;
}

namespace {

ErrorCode writeExpertSection(WeightStreamingPolicy& domain, const std::vector<const Op*>& ops,
                             const std::string& source, bool fp16) {
    if (source.empty()) {
        return INVALID_VALUE;
    }
    FileLoader file(source.c_str(), true);
    const int64_t sourceSize = file.limit();
    if (sourceSize < 0) {
        MNN_ERROR("IndexedLinear: cannot open expert weight source\n");
        return INVALID_VALUE;
    }
    std::vector<ExpertBankSource> descs;
    descs.reserve(ops.size());
    std::vector<PackedBank> banks;
    // Metal's record description per bank, kept locally: the sidecar only carries its encoded bytes.
    std::vector<IndexedLinearPackedLayout> layouts;
    int64_t maxRecordStride = 0;
    for (auto op : ops) {
        if (op->externalPath() && op->externalPath()->size()) {
            return NOT_SUPPORT;
        }
        descs.emplace_back();
        auto& desc = descs.back();
        auto code = IndexedLinearCommon::buildExpertBankSource(op, desc, sourceSize);
        if (code != NO_ERROR) {
            return code;
        }
        IndexedLinearCommon::BankLayout layout;
        code = IndexedLinearCommon::inspectExpertBankLayout(file, desc, layout);
        if (code != NO_ERROR) {
            return code;
        }
        IndexedLinearPackedLayout packed;
        if (IndexedLinearPackedLayout::resolve(desc, layout, fp16, packed) != NO_ERROR ||
            packed.weightStride % alignof(float)) {
            return INVALID_VALUE;
        }
        PackedBank bank;
        bank.name = desc.name;
        bank.experts = int(desc.projections.size());
        // Metal owns the record shape: layout and slice sizes travel as one opaque blob.
        metalPackRecordMeta(packed, packedSegmentsHash(desc), bank.layoutMeta);
        bank.recordStride = packed.weightStride + packed.scaleBytes() + packed.biasBytes();
        maxRecordStride = std::max(maxRecordStride, bank.recordStride);
        banks.push_back(std::move(bank));
        layouts.push_back(packed);
    }
    OffloadWeights::Range section;
    const auto indexCode = appendExpertIndex(*domain.weights, banks, section);
    if (indexCode != NO_ERROR) {
        return indexCode;
    }
    // Single reusable staging buffer across all banks and experts; never map the expert section.
    std::vector<float> bytes(static_cast<size_t>(maxRecordStride / sizeof(float)));
    auto dst = reinterpret_cast<uint8_t*>(bytes.data());
    std::shared_ptr<ConvolutionCommon::Int8Common> weight;
    std::vector<float> bias;
    for (size_t i = 0; i < banks.size(); ++i) {
        const auto& bank = banks[i];
        const auto& packed = layouts[i];
        for (int e = 0; e < bank.experts; ++e) {
            auto code = IndexedLinearCommon::readOneProjection(file, descs[i], e, weight, bias);
            if (code != NO_ERROR) {
                return code;
            }
            IndexedLinearPackedLayout layout;
            code = IndexedLinearPackedLayout::resolve(*weight, descs[i].inputChannels,
                                                      descs[i].outputChannels, descs[i].fuseSwiGLU, fp16, layout);
            // Any layout field that moved changes the stored bytes, so the whole description must agree.
            if (code != NO_ERROR || !layout.sameAs(packed)) {
                return INVALID_VALUE;
            }
            IndexedLinearSlot slot{dst, reinterpret_cast<float*>(dst + packed.weightStride),
                                   reinterpret_cast<float*>(dst + packed.weightStride + packed.scaleBytes())};
            packIndexedLinearExpert(slot, *weight, bias.data(), layout);
            code = domain.weights->append(dst, bank.recordStride);
            if (code != NO_ERROR) {
                return code;
            }
            const auto& proj = descs[i].projections[e];
            domain.resource->replacedRanges.push_back({uint64_t(proj.offset),
                uint64_t(proj.weightBytes + proj.alphaBytes + proj.biasBytes)});
        }
    }
    return domain.weights->setExperts(section) ? NO_ERROR : INVALID_VALUE;
}

} // namespace

ErrorCode MetalWeightStreamingResource::prepare(Backend& backend, const std::vector<const Op*>& banks,
                                              const std::string& source) {
    auto& metal = static_cast<MetalBackend&>(backend);
    auto& domain = policy;
    auto context = metal.context();
    auto fail = [&domain](ErrorCode code, const std::string& bank, const char* stage) {
        domain.fail(code, bank, stage);
        MNN_ERROR("IndexedLinear: strict streaming bank %s failed at %s (%d)\n", bank.c_str(), stage, (int)code);
        return code;
    };
    const bool fp16 = metal.useFp16InsteadFp32();
    if (cache && !cache->matches(context, fp16)) {
        return fail(INVALID_VALUE, "", "cache");
    }
    MetalExpertWeightCache::SlotSpec spec;
    if (domain.weights->building()) {
        if (domain.weights->experts().size) {
            return fail(NOT_SUPPORT, "", "routed experts split across static pipelines");
        }
        const auto code = writeExpertSection(domain, banks, source, fp16);
        if (code != NO_ERROR) {
            return fail(code, "", "pack experts");
        }
    }
    const auto region = domain.weights->experts();
    std::unique_ptr<ExpertWeightReader> blockReader;
    if (!cache) {
        blockReader.reset(new ExpertWeightReader);
        // Open the temporary file read-only. For published files, pin the verified generation.
        const int readerFd = domain.weights->building() ? -1 : domain.weights->descriptor();
        if (!region.size || !blockReader->open(domain.weights->path(), region.offset, region.size, readerFd)) {
            return fail(INVALID_VALUE, "", "expert index");
        }
    }
    const auto& reader = cache ? *cache->reader : *blockReader;
    std::vector<MetalExpertWeightCache::Bank> prepared;
    prepared.reserve(banks.size());
    std::set<std::string> names;
    for (auto op : banks) {
        const std::string name = op->name() ? op->name()->str() : "";
        ExpertBankSource desc;
        auto status = IndexedLinearCommon::buildExpertBankSource(op, desc);
        if (status != NO_ERROR) {
            return fail(status, name, "source");
        }
        const auto* row = reader.find(name);
        IndexedLinearPackedLayout meta;
        uint64_t segmentsHash = 0;
        if (!row || !metalUnpackRecordMeta(row->layoutMeta, meta, segmentsHash) ||
            (meta.bits != 4 && meta.bits != 8) || meta.blockSize <= 0 ||
            meta.blockSize % 4 || meta.blockCount <= 0 ||
            meta.inputChannels != desc.inputChannels ||
            meta.outputChannels != desc.outputChannels || meta.fp16 != fp16 ||
            int64_t(meta.blockCount) * meta.blockSize != desc.inputChannels) {
            return fail(INVALID_VALUE, name, "expert layout");
        }
        IndexedLinearCommon::BankLayout layout;
        layout.bits = meta.bits;
        layout.blockSize = meta.blockSize;
        layout.blockCount = meta.blockCount;
        if (name.empty() || !names.insert(name).second) {
            return fail(INVALID_VALUE, name, "name");
        }
        IndexedLinearPackedLayout packed;
        if (IndexedLinearPackedLayout::resolve(desc, layout, fp16, packed) != NO_ERROR ||
            !meta.sameAs(packed) || row->experts != int(desc.projections.size()) ||
            segmentsHash != packedSegmentsHash(desc) ||
            row->recordStride != packed.weightStride + packed.scaleBytes() + packed.biasBytes()) {
            return fail(INVALID_VALUE, name, "bank index");
        }
        std::vector<int64_t> segments;
        segments.reserve(4 * desc.projections.size());
        for (const auto& projection : desc.projections) {
            segments.insert(segments.end(), {projection.offset, projection.weightBytes,
                                             projection.alphaBytes, projection.biasBytes});
        }
        // The immutable record already matched the graph layout above.
        auto previous = bankSegments.find(row);
        if (previous != bankSegments.end()) {
            if (previous->second != segments) {
                return fail(INVALID_VALUE, name, "bank segments");
            }
            continue;
        }
        bankSegments.emplace(row, std::move(segments));
        spec.weightBytes = std::max(spec.weightBytes, packed.weightStride);
        spec.scaleBytes = std::max(spec.scaleBytes, int(packed.scaleBytes()));
        spec.biasBytes = std::max(spec.biasBytes, int(packed.biasBytes()));
        spec.fuseSwiGLU = spec.fuseSwiGLU || desc.fuseSwiGLU;
        prepared.push_back({row, packed, -1});
    }
    if (!cache) {
        // Only adjacent expert ops sharing the same graph edge and route IDs
        // can hand off a lease. Buffer addresses alone can be recycled.
        for (size_t i = 1; i < banks.size() && prepared.size() == banks.size(); ++i) {
            const auto* gate = banks[i - 1];
            const auto* down = banks[i];
            const auto* in = down->inputIndexes();
            const auto* out = gate->outputIndexes();
            const auto* ids = gate->inputIndexes();
            if (!gate->main_as_IndexedLinearParam()->routeWeight() && down->main_as_IndexedLinearParam()->routeWeight() &&
                in && in->size() == 3 && out && out->size() == 1 && ids && ids->size() == 2 &&
                out->Get(0) == in->Get(0) && ids->Get(1) == in->Get(1) &&
                prepared[i - 1].record->experts == prepared[i].record->experts) {
                prepared[i - 1].downBank = int(i);
            }
        }
        ErrorCode status;
        cache = MetalExpertWeightCache::create(context, fp16, spec, domain.config,
                                                std::move(blockReader), status);
        if (!cache) {
            return fail(status, banks[0]->name() ? banks[0]->name()->str() : "", "slot allocation");
        }
    }
    for (const auto& item : prepared) {
        if (!cache->registerBank(item)) {
            return fail(INVALID_VALUE, item.record->name, "slot capacity");
        }
    }
    return NO_ERROR;
}

void MetalWeightStreamingResource::begin(Backend& backend) {
    ++owner;
    if (backend.type() != backendType) {
        return;
    }
    auto& metal = static_cast<MetalBackend&>(backend);
    slot = layoutSlot = 0;
    tied = false;
    metal.mRearranging = this;
    start = metal.weightCheckpoint();
}

void MetalWeightStreamingResource::end(Backend& backend, bool keep) {
    if (backend.type() != backendType) {
        return;
    }
    auto& metal = static_cast<MetalBackend&>(backend);
    if (!keep && metal.buildingStaticWeights()) {
        metal.rollbackWeightCheckpoint(start);
    }
    pending.clear();
    metal.mRearranging = nullptr;
}

ErrorCode MetalWeightStreamingResource::finish(Backend& backend, const OffloadWeights& weights) {
    if (backend.type() != backendType || !cache || !weights.experts().size) {
        return NOT_SUPPORT;
    }
    if (!weights.building() && (bindingsUsed.size() != weights.staticBindings().size() ||
                                layoutsUsed.size() != weights.quantLayoutCount())) {
        return INVALID_VALUE;
    }
    // WeightView retains each mapped block used by an execution or clone.
    allocator.reset();
    decltype(blocks)().swap(blocks);
    bankSegments.clear();
    bindingsUsed.clear();
    layoutsUsed.clear();
    decltype(pending)().swap(pending);
    return static_cast<MetalBackend&>(backend).runtime()->runFailed() ? INPUT_DATA_ERROR : NO_ERROR;
}

} // namespace MNN
#endif // MNN_METAL_ENABLED

#endif // MNN_EXPERT_STREAMING
