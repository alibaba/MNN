//
//  OffloadWeights.hpp
//  MNN
//
//  Created by MNN on 2026/12/18.
//  Copyright © 2026, Alibaba Group Holding Limited
//

#ifndef MNN_OFFLOAD_WEIGHTS_HPP
#define MNN_OFFLOAD_WEIGHTS_HPP

#if defined(MNN_EXPERT_STREAMING) && !defined(_WIN32)
#include "core/FileLoader.hpp"
#include <MNN/ErrorCode.hpp>
#include <array>
#include <map>
#include <mutex>

namespace MNN {

// Disk layout for offloaded weights: a section of expert records, a page-separated pool of fixed
// buffers a caller may bind without copying, and the remaining raw external weights. The footer
// indexes these sections; raw ranges preserve the logical offsets in the model without keeping the
// replaced payloads. This class moves and maps bytes only: it never interprets a section's content.
class MNN_PUBLIC OffloadWeights {
public:
    struct Range {
        Range(uint64_t offset = 0, uint64_t size = 0) : offset(offset), size(size) {}
        uint64_t offset;
        uint64_t size;
    };
    // The static pool shares the packed-expert file and its publication point.
    // A binding identifies the slice returned by the mainline static allocator,
    // not a separately saved op or a process-local GPU address.
    struct StaticBinding {
        // owner and slot name the requesting op, kind is a tag of that caller's choosing: this
        // file only requires kind to be non-zero and looks bindings up by the triple.
        uint32_t owner, slot, kind, block;
        uint64_t offset, size;
    };
    // Information computed by the mainline quant decoder and needed to size
    // its static tensors without running that decoder on a cache hit.
    struct QuantLayout {
        uint32_t owner, slot, inputChannels, bits, alphaCount, asymmetric;
    };
    enum class State { Ready, Missing, Incompatible, Invalid };
    // On-disk alignment of every static pool block, baked into the format instead of following
    // the host: one generation then stays reusable on machines with other page sizes. A caller
    // needing a stricter alignment must raise this value, which retires every existing generation.
    static constexpr uint64_t BufferAlignment = 16384;

    ~OffloadWeights();
    OffloadWeights(const OffloadWeights&) = delete;
    OffloadWeights& operator=(const OffloadWeights&) = delete;

    static uint64_t hash(const void* bytes, size_t size, uint64_t seed = 14695981039346656037ull);
    // Only inspect metadata. A missing original is represented by version 0.
    static bool sourceVersion(const std::string& path, uint64_t offset, uint64_t length, uint64_t& version);
    // `model` identifies the graph the generation was built from and is the only content guard on a
    // hit: a generation survives its originals, so nothing else proves these bytes belong here.
    // `layout` is an opaque packing-format tag chosen by the caller and never interpreted below.
    // `source` only reports an outdated generation; callers with no original to consult pass 0.
    static State open(const std::string& path, uint64_t model, uint32_t layout, std::shared_ptr<OffloadWeights>& result,
                      uint64_t source = 0);
    static std::shared_ptr<OffloadWeights> create(const std::string& path, uint64_t model, uint32_t layout,
                                                   uint64_t source, const std::string& sourceFile);

    ErrorCode append(const void* bytes, size_t size, Range* result = nullptr);
    bool setExperts(Range region);
    ErrorCode reserveStatic(uint64_t size);
    std::shared_ptr<void> mapStatic(size_t block);
    bool addStaticBinding(const StaticBinding& binding);
    void rollbackStaticBindings(size_t bindings, size_t layouts);
    bool hasStaticBindings(uint32_t owner) const;
    const std::vector<Range>& staticBlocks() const { return mStaticBlocks; }
    const std::vector<StaticBinding>& staticBindings() const { return mStaticBindings; }
    size_t quantLayoutCount() const { return mQuantLayouts.size(); }
    bool addQuantLayout(const QuantLayout& layout);
    const StaticBinding* staticBinding(uint32_t owner, uint32_t slot, uint32_t kind) const;
    const QuantLayout* quantLayout(uint32_t owner, uint32_t slot) const;
    ErrorCode addRaw(const std::vector<Range>& excluded, const std::vector<Range>& required);
    ErrorCode seal();
    ErrorCode publish();

    bool building() const { return mOriginal != nullptr; }
    const std::string& path() const { return mPath; }
    Range experts() const { return mExperts; }
    int descriptor() const { return mFd; }
    bool readRaw(void* buffer, size_t size, uint64_t offset) const;
    bool hasRaw(uint64_t offset, uint64_t size) const;
    int64_t rawSize() const { return mRawSize; }

private:
    OffloadWeights() = default;
    bool writeAt(const void* bytes, size_t size, uint64_t offset);
    bool validate(uint64_t limit) const;

    int mFd = -1;
    std::string mPath, mFinalPath;
    uint64_t mModel = 0, mSource = 0, mCursor = 0;
    uint32_t mLayout = 0;
    std::unique_ptr<FileLoader> mOriginal;
    mutable std::mutex mOriginalMutex;
    std::vector<std::shared_ptr<void>> mWritableMappings;
    int64_t mRawSize = -1;
    Range mExperts;
    std::vector<Range> mStaticBlocks;
    std::vector<StaticBinding> mStaticBindings;
    std::vector<QuantLayout> mQuantLayouts;
    std::map<uint64_t, Range> mRaw;
};

// One destination range of a record. A record is the concatenation of its slices, in file order.
struct RecordSlice {
    void* dst;
    int64_t size;
};

// A record's slice count cap keeps the read path allocation-free; a writer that needs more
// ranges packs them into one slice.
constexpr int kRecordSliceMax = 3; // Weight, scale and bias.

// Expert e's record sits at dataOffset + e * recordStride. layoutMeta is stored, validated for
// size and copied back verbatim, never interpreted: only the writer knows its meaning.
struct PackedBank {
    std::string name;
    int experts = 0;
    int64_t dataOffset = 0, recordStride = 0;
    std::vector<uint8_t> layoutMeta;
};

// Assign offsets and append the directory. Append records in bank order, then commit with setExperts(section).
MNN_PUBLIC ErrorCode appendExpertIndex(OffloadWeights& weights, std::vector<PackedBank>& banks,
                                      OffloadWeights::Range& section);

// Reads the packed expert section of a unified weight file using pread/preadv.
class MNN_PUBLIC ExpertWeightReader {
public:
    ~ExpertWeightReader();
    bool open(const std::string& path, uint64_t base, uint64_t length, int sourceFd);
    const PackedBank* find(const std::string& name) const;
    bool readRecord(const PackedBank& bank, int expert, const RecordSlice* slices, int count) const;
    void setNoCache(bool enable) const;

private:
    void close();
    std::vector<PackedBank> mBanks;
    uint64_t mFileSize = 0, mBase = 0;
    int mFd = -1;
};

} // namespace MNN
#endif
#endif
