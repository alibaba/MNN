//
//  OffloadWeights.cpp
//  MNN
//
//  Created by MNN on 2026/12/18.
//  Copyright © 2026, Alibaba Group Holding Limited
//

#include "core/OffloadWeights.hpp"

#if defined(MNN_EXPERT_STREAMING) && !defined(_WIN32)
#include "core/IndexedLinearCommon.hpp"
#include "core/ExpertOffload.hpp"
#include "core/MNNFileUtils.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <tuple>
#include <unistd.h>

namespace MNN {
namespace {
constexpr char kMagic[] = "MNNOFLD2";
constexpr char kLegacyMagic[] = "MNNOFLD1";
constexpr uint64_t kMaxIndex = 16 * 1024 * 1024;
constexpr uint32_t kMaxEntries = 100000;
constexpr uint64_t kFooterSize = 8 + 6 * sizeof(uint64_t);
using Range = OffloadWeights::Range;

bool inBounds(uint64_t offset, uint64_t size, uint64_t limit) {
    return offset <= limit && size <= limit - offset;
}

void put(std::vector<uint8_t>& bytes, uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) {
        bytes.push_back(uint8_t(value >> (i * 8)));
    }
}
void put(std::vector<uint8_t>& bytes, Range value) {
    put(bytes, value.offset);
    put(bytes, value.size);
}

struct Cursor {
    const uint8_t* p;
    size_t left;
    bool get(uint64_t& value) {
        if (left < 8) {
            return false;
        }
        value = 0;
        for (unsigned i = 0; i < 8; ++i) {
            value |= uint64_t(p[i]) << (i * 8);
        }
        p += 8;
        left -= 8;
        return true;
    }
    bool get(uint32_t& value) {
        uint64_t n;
        if (!get(n) || n > UINT32_MAX) {
            return false;
        }
        value = uint32_t(n);
        return true;
    }
    bool get(Range& range) { return get(range.offset) && get(range.size); }
};
} // namespace

constexpr uint64_t OffloadWeights::BufferAlignment;

// Closes the file descriptor and removes an unpublished temporary artifact.
OffloadWeights::~OffloadWeights() {
    if (mFd >= 0) {
        ::close(mFd);
    }
    if (!mFinalPath.empty()) {
        ::unlink(mPath.c_str());
    }
}

// Computes a 64-bit FNV-1a hash over a byte range.
uint64_t OffloadWeights::hash(const void* bytes, size_t size, uint64_t seed) {
    const auto* p = static_cast<const uint8_t*>(bytes);
    while (size--) {
        seed = (seed ^ *p++) * 1099511628211ull;
    }
    return seed;
}

// Writes all bytes at a given file offset via pwrite, retrying on EINTR.
bool OffloadWeights::writeAt(const void* bytes, size_t size, uint64_t offset) {
    auto p = static_cast<const uint8_t*>(bytes);
    while (size) {
        const auto n = ::pwrite(mFd, p, std::min(size, size_t(1 << 27)), off_t(offset));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        p += n;
        size -= n;
        offset += n;
    }
    return true;
}

// Reads all bytes from a given file offset via pread, retrying on EINTR.
static bool readFullyAt(int fd, void* bytes, size_t size, uint64_t offset) {
    auto p = static_cast<uint8_t*>(bytes);
    while (size) {
        const auto n = ::pread(fd, p, std::min(size, size_t(1 << 27)), off_t(offset));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        p += n;
        size -= n;
        offset += n;
    }
    return true;
}

// Computes a metadata-based version stamp for a source weight file without reading its contents.
bool OffloadWeights::sourceVersion(const std::string& path, uint64_t offset, uint64_t length, uint64_t& version) {
    version = 0;
    if (path.empty()) {
        return true;
    }
    struct stat info;
    if (::stat(path.c_str(), &info) != 0) {
        return errno == ENOENT;
    }
    if (!S_ISREG(info.st_mode) || info.st_size < 0 || !inBounds(offset, length, info.st_size)) {
        return false;
    }
#ifdef __APPLE__
    const auto& modified = info.st_mtimespec;
#else
    const auto& modified = info.st_mtim;
#endif
    // This is a local change detector, not a content digest. Never open the original on reuse.
    const uint64_t stamp[] = {uint64_t(info.st_dev), uint64_t(info.st_ino), uint64_t(info.st_size),
                              uint64_t(modified.tv_sec), uint64_t(modified.tv_nsec), offset, length};
    version = hash(stamp, sizeof(stamp));
    if (!version) {
        version = 1;
    }
    return true;
}

// Creates a temporary offload weight file in write mode for atomic publishing later.
std::shared_ptr<OffloadWeights> OffloadWeights::create(const std::string& path, uint64_t model, uint32_t layout,
                                                       uint64_t source, const std::string& sourceFile) {
    std::unique_ptr<FileLoader> original(new FileLoader(sourceFile.c_str(), true));
    const auto length = original->limit();
    if (length < 0) {
        return nullptr;
    }
    std::string pattern = path + ".tmp.XXXXXX";
    const int fd = ::mkstemp(&pattern[0]);
    if (fd < 0) {
        return nullptr;
    }
    ::fcntl(fd, F_SETFD, FD_CLOEXEC);
    std::shared_ptr<OffloadWeights> result(new OffloadWeights);
    result->mPath = std::move(pattern);
    result->mFinalPath = path;
    result->mFd = fd;
    result->mModel = model;
    result->mSource = source;
    result->mLayout = layout;
    result->mRawSize = length;
    result->mOriginal = std::move(original);
    return result;
}

ErrorCode OffloadWeights::append(const void* bytes, size_t size, Range* result) {
    if (!building() || !size || !inBounds(mCursor, size, INT64_MAX)) {
        return INVALID_VALUE;
    }
    if (!writeAt(bytes, size, mCursor)) {
        return FILE_CREATE_FAILED;
    }
    if (result) {
        *result = {mCursor, size};
    }
    mCursor += size;
    return NO_ERROR;
}

// Records the packed expert payload region within the artifact being built.
bool OffloadWeights::setExperts(Range region) {
    if (!building() || mExperts.size || !region.size || !inBounds(region.offset, region.size, mCursor)) {
        return false;
    }
    mExperts = region;
    return true;
}

// Preallocates an aligned static pool block at the current cursor for mmap writes.
ErrorCode OffloadWeights::reserveStatic(uint64_t size) {
    const auto begin = (mCursor + BufferAlignment - 1) & ~(BufferAlignment - 1);
    if (!building() || !size || size % BufferAlignment || !inBounds(begin, size, INT64_MAX)) {
        return INVALID_VALUE;
    }
#ifdef __APPLE__
    // Allocate from the current physical EOF (which may include a previous
    // rounded extent), then expose the new logical range to mmap.
    fstore_t store = {};
    store.fst_flags = F_ALLOCATEALL;
    store.fst_posmode = F_PEOFPOSMODE;
    store.fst_length = off_t(begin + size - mCursor);
    if (::fcntl(mFd, F_PREALLOCATE, &store) != 0 || ::ftruncate(mFd, off_t(begin + size)) != 0) {
        return FILE_RESIZE_FAILED;
    }
#elif defined(__linux__) && !defined(__ANDROID__)
    if (::posix_fallocate(mFd, off_t(begin), off_t(size)) != 0) {
        return FILE_RESIZE_FAILED;
    }
#else
    return NOT_SUPPORT;
#endif
    mCursor = begin + size;
    mStaticBlocks.emplace_back(begin, size);
    return NO_ERROR;
}

// Writer mappings stay at the same address for the lifetime of their Metal buffers.
std::shared_ptr<void> OffloadWeights::mapStatic(size_t block) {
    const bool writable = building();
    if (block >= mStaticBlocks.size() || (writable && block != mWritableMappings.size())) {
        return nullptr;
    }
    const auto& range = mStaticBlocks[block];
    if (!range.size || range.size > SIZE_MAX || range.offset % BufferAlignment ||
        range.size % BufferAlignment || !inBounds(range.offset, range.size, mCursor)) {
        return nullptr;
    }
    const auto size = size_t(range.size);
    auto ptr = ::mmap(nullptr, size, PROT_READ | (writable ? PROT_WRITE : 0), MAP_SHARED, mFd, off_t(range.offset));
    if (ptr == MAP_FAILED) {
        return nullptr;
    }
    std::shared_ptr<void> mapping(ptr, [size](void* p) { ::munmap(p, size); });
    if (writable) {
        mWritableMappings.push_back(mapping);
    }
    return mapping;
}

// Registers a static buffer binding inside a reserved static block.
bool OffloadWeights::addStaticBinding(const StaticBinding& binding) {
    if (!building() || !binding.owner || !binding.kind || !binding.size || binding.block >= mStaticBlocks.size() ||
        binding.offset % 64 || !inBounds(binding.offset, binding.size, mStaticBlocks[binding.block].size)) {
        return false;
    }
    mStaticBindings.push_back(binding);
    return true;
}

namespace {
std::tuple<uint32_t, uint32_t, uint32_t> bindingKey(const OffloadWeights::StaticBinding& binding) {
    return std::make_tuple(binding.owner, binding.slot, binding.kind);
}
std::pair<uint32_t, uint32_t> layoutKey(const OffloadWeights::QuantLayout& layout) {
    return std::make_pair(layout.owner, layout.slot);
}
} // namespace

// Registers quantization layout metadata for a static weight owner and slot.
bool OffloadWeights::addQuantLayout(const QuantLayout& layout) {
    if (!building()) {
        return false;
    }
    mQuantLayouts.push_back(layout);
    return true;
}

// Reverts recently appended static bindings and quant layouts to prior counts.
void OffloadWeights::rollbackStaticBindings(size_t bindings, size_t layouts) {
    if (building() && bindings <= mStaticBindings.size() && layouts <= mQuantLayouts.size()) {
        mStaticBindings.resize(bindings);
        mQuantLayouts.resize(layouts);
    }
}

// Checks via binary search whether any static bindings exist for the given owner.
bool OffloadWeights::hasStaticBindings(uint32_t owner) const {
    const auto iter = std::lower_bound(mStaticBindings.begin(), mStaticBindings.end(), owner,
        [](const StaticBinding& b, uint32_t key) { return b.owner < key; });
    return iter != mStaticBindings.end() && iter->owner == owner;
}

// Looks up a static binding by (owner, slot, kind) using binary search.
const OffloadWeights::StaticBinding* OffloadWeights::staticBinding(uint32_t owner, uint32_t slot, uint32_t kind) const {
    const auto key = std::make_tuple(owner, slot, kind);
    const auto iter = std::lower_bound(mStaticBindings.begin(), mStaticBindings.end(), key,
        [](const StaticBinding& binding, const decltype(key)& k) { return bindingKey(binding) < k; });
    return iter != mStaticBindings.end() && bindingKey(*iter) == key ? &*iter : nullptr;
}

// Looks up a quantization layout by (owner, slot) using binary search.
const OffloadWeights::QuantLayout* OffloadWeights::quantLayout(uint32_t owner, uint32_t slot) const {
    const auto key = std::make_pair(owner, slot);
    const auto iter = std::lower_bound(mQuantLayouts.begin(), mQuantLayouts.end(), key,
        [](const QuantLayout& layout, const decltype(key)& k) { return layoutKey(layout) < k; });
    return iter != mQuantLayouts.end() && layoutKey(*iter) == key ? &*iter : nullptr;
}

// Copies unreplaced and explicitly required raw ranges from the source weight file.
ErrorCode OffloadWeights::addRaw(const std::vector<Range>& excluded, const std::vector<Range>& required) {
    if (!building()) {
        return INVALID_VALUE;
    }
    auto& source = *mOriginal;
    const auto sourceSize = mRawSize;
    // Keep the complement of repacked ranges, plus any raw ranges shared by a
    // different consumer (for example the original tied embedding rows).
    std::map<uint64_t, std::array<int64_t, 2>> events;
    events[0];
    events[sourceSize];
    for (int kind = 0; kind < 2; ++kind) {
        for (const auto& r : kind == 0 ? excluded : required) {
            if (!inBounds(r.offset, r.size, sourceSize)) {
                return INVALID_VALUE;
            }
            ++events[r.offset][kind];
            --events[r.offset + r.size][kind];
        }
    }
    std::vector<uint8_t> buffer;
    auto copy = [&](uint64_t begin, uint64_t end) -> ErrorCode {
        if (source.offset(begin) != 0) {
            return FILE_SEEK_FAILED;
        }
        if (buffer.empty()) {
            buffer.resize(1 << 20);
        }
        const Range raw{mCursor, end - begin};
        for (uint64_t pos = begin; pos < end;) {
            const size_t n = std::min<uint64_t>(buffer.size(), end - pos);
            if (!source.read(reinterpret_cast<char*>(buffer.data()), n)) {
                return INPUT_DATA_ERROR;
            }
            const auto code = append(buffer.data(), n);
            if (code != NO_ERROR) {
                return code;
            }
            pos += n;
        }
        return mRaw.emplace(begin, raw).second ? NO_ERROR : INVALID_VALUE;
    };
    int64_t omit = 0, keep = 0;
    uint64_t begin = 0;
    for (const auto& entry : events) {
        const bool wasRaw = !omit || keep;
        omit += entry.second[0];
        keep += entry.second[1];
        const bool isRaw = !omit || keep;
        if (wasRaw && (!isRaw || entry.first == uint64_t(mRawSize)) && begin < entry.first) {
            const auto code = copy(begin, entry.first);
            if (code != NO_ERROR) {
                return code;
            }
        }
        if (!wasRaw && isRaw) {
            begin = entry.first;
        }
    }
    return NO_ERROR;
}

// Checks whether a source raw byte range is stored in this artifact.
bool OffloadWeights::hasRaw(uint64_t offset, uint64_t size) const {
    if (mRawSize < 0 || !inBounds(offset, size, mRawSize)) {
        return false;
    }
    if (!size) {
        return true;
    }
    auto it = mRaw.upper_bound(offset);
    return it != mRaw.begin() && (--it, inBounds(offset - it->first, size, it->second.size));
}

// Reads a stored raw byte range from the artifact by its original source offset.
bool OffloadWeights::readRaw(void* buffer, size_t size, uint64_t offset) const {
    // The same locator is retained by pipelines and clones after conversion.
    if (building()) {
        std::lock_guard<std::mutex> lock(mOriginalMutex);
        return inBounds(offset, size, mRawSize) &&
               (mOriginal->position() == int64_t(offset) || mOriginal->offset(offset) == 0) &&
               mOriginal->read(static_cast<char*>(buffer), size);
    }
    if (!hasRaw(offset, size)) {
        return false;
    }
    if (!size) {
        return true;
    }
    const auto it = std::prev(mRaw.upper_bound(offset));
    return readFullyAt(mFd, buffer, size, it->second.offset + offset - it->first);
}

// Verifies index counts, alignments, ordering, bounds, and non-overlap of all artifact ranges.
bool OffloadWeights::validate(uint64_t limit) const {
    if (mRawSize < 0 || !mExperts.size || mRaw.size() > kMaxEntries ||
        mStaticBlocks.size() > kMaxEntries || mStaticBindings.size() > kMaxEntries || mQuantLayouts.size() > kMaxEntries) {
        return false;
    }
    std::vector<Range> ranges{mExperts};
    for (const auto& block : mStaticBlocks) {
        if (!block.size || block.offset % BufferAlignment || block.size % BufferAlignment) {
            return false;
        }
        ranges.push_back(block);
    }
    std::vector<std::vector<Range>> slices(mStaticBlocks.size());
    for (size_t i = 0; i < mStaticBindings.size(); ++i) {
        const auto& b = mStaticBindings[i];
        if (!b.owner || !b.kind || !b.size || b.block >= mStaticBlocks.size() || b.offset % 64 ||
            !inBounds(b.offset, b.size, mStaticBlocks[b.block].size) ||
            (i > 0 && bindingKey(mStaticBindings[i - 1]) >= bindingKey(b))) {
            return false;
        }
        slices[b.block].emplace_back(b.offset, b.size);
    }
    for (auto& block : slices) {
        std::sort(block.begin(), block.end(), [](const Range& a, const Range& b) { return a.offset < b.offset; });
        uint64_t end = 0;
        for (const auto& r : block) {
            if (r.offset < end) {
                return false;
            }
            end = r.offset + r.size;
        }
    }
    for (size_t i = 0; i < mQuantLayouts.size(); ++i) {
        const auto& q = mQuantLayouts[i];
        // Which bit widths a payload can actually use is the consumer's decision; this layer only
        // refuses values that could size an unbounded read downstream.
        if (!q.owner || !q.inputChannels || q.inputChannels > INT32_MAX || q.alphaCount > INT32_MAX || q.asymmetric > 1 ||
            q.bits > 32 || (q.bits ? !q.alphaCount : q.alphaCount || q.asymmetric) ||
            (i > 0 && layoutKey(mQuantLayouts[i - 1]) >= layoutKey(q))) {
            return false;
        }
    }
    uint64_t rawEnd = 0;
    for (const auto& entry : mRaw) {
        if (entry.first < rawEnd || !entry.second.size || !inBounds(entry.first, entry.second.size, mRawSize)) {
            return false;
        }
        rawEnd = entry.first + entry.second.size;
        ranges.push_back(entry.second);
    }
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.offset < b.offset; });
    uint64_t end = 0;
    for (const auto& r : ranges) {
        if (r.offset < end || !inBounds(r.offset, r.size, limit)) {
            return false;
        }
        end = r.offset + r.size;
    }
    return true;
}

// Validates, syncs mmap blocks, writes the index and hashed footer, and fsyncs the artifact.
ErrorCode OffloadWeights::seal() {
    if (!building()) {
        return INVALID_VALUE;
    }
    std::sort(mStaticBindings.begin(), mStaticBindings.end(), [](const StaticBinding& a, const StaticBinding& b) {
        return bindingKey(a) < bindingKey(b);
    });
    std::sort(mQuantLayouts.begin(), mQuantLayouts.end(), [](const QuantLayout& a, const QuantLayout& b) {
        return layoutKey(a) < layoutKey(b);
    });
    if (!validate(mCursor)) {
        return INVALID_VALUE;
    }
    // All GPU initialization has finished. Never truncate or remap live no-copy buffers.
    if (mWritableMappings.size() != mStaticBlocks.size()) {
        return INVALID_VALUE;
    }
    for (size_t i = 0; i < mStaticBlocks.size(); ++i) {
        auto ptr = mWritableMappings[i].get();
        const size_t length = mStaticBlocks[i].size;
        if (::mprotect(ptr, length, PROT_READ) != 0 || ::msync(ptr, length, MS_SYNC) != 0) {
            return FILE_CLOSE_FAILED;
        }
    }
    mWritableMappings.clear();
    std::vector<uint8_t> index;
    put(index, mExperts);
    put(index, uint64_t(mRawSize));
    put(index, mRaw.size());
    put(index, mStaticBlocks.size());
    put(index, mStaticBindings.size());
    put(index, mQuantLayouts.size());
    for (const auto& block : mStaticBlocks) {
        put(index, block);
    }
    for (const auto& b : mStaticBindings) {
        put(index, b.owner);
        put(index, b.slot);
        put(index, b.kind);
        put(index, b.block);
        put(index, b.offset);
        put(index, b.size);
    }
    for (const auto& q : mQuantLayouts) {
        put(index, q.owner);
        put(index, q.slot);
        put(index, q.inputChannels);
        put(index, q.bits);
        put(index, q.alphaCount);
        put(index, q.asymmetric);
    }
    for (const auto& raw : mRaw) {
        put(index, raw.first);
        put(index, raw.second);
    }
    if (index.size() > kMaxIndex || !inBounds(mCursor, index.size() + kFooterSize, INT64_MAX)) {
        return INVALID_VALUE;
    }
    std::vector<uint8_t> footer(kMagic, kMagic + 8);
    put(footer, mModel);
    put(footer, mSource);
    put(footer, mLayout);
    put(footer, mCursor);
    put(footer, index.size());
    put(footer, hash(footer.data(), footer.size(), hash(index.data(), index.size())));
    if (!writeAt(index.data(), index.size(), mCursor) ||
        !writeAt(footer.data(), footer.size(), mCursor + index.size())) {
        return FILE_CREATE_FAILED;
    }
    if (::fsync(mFd) != 0) {
        return FILE_CLOSE_FAILED;
    }
    std::shared_ptr<OffloadWeights> verified;
    if (open(mPath, mModel, mLayout, verified, mSource) != State::Ready) {
        return FILE_OPEN_FAILED;
    }
    std::swap(mFd, verified->mFd);
    mOriginal.reset();
    return NO_ERROR;
}

// Atomically renames the sealed temporary artifact to its final path and fsyncs the directory.
ErrorCode OffloadWeights::publish() {
    if (building() || mFinalPath.empty()) {
        return INVALID_VALUE;
    }
    const auto slash = mFinalPath.find_last_of('/');
    const auto parent = slash == std::string::npos ? "." : mFinalPath.substr(0, std::max(size_t(1), slash));
    const int dir = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir < 0) {
        return FILE_OPEN_FAILED;
    }
    if (::rename(mPath.c_str(), mFinalPath.c_str()) != 0) {
        ::close(dir);
        return FILE_CREATE_FAILED;
    }
    // Rename is the commit point. If the following sync fails, the complete
    // generation is visible, but durability across a crash is not confirmed.
    mPath.swap(mFinalPath);
    mFinalPath.clear();
    int result;
    do {
        result = ::fsync(dir);
    } while (result != 0 && errno == EINTR);
    ::close(dir);
    return result == 0 ? NO_ERROR : FILE_CLOSE_FAILED;
}

// Opens an existing offload artifact, verifies its footer/index digest, and checks compatibility.
OffloadWeights::State OffloadWeights::open(const std::string& path, uint64_t model, uint32_t layout,
                                           std::shared_ptr<OffloadWeights>& result, uint64_t source) {
    result.reset();
    std::shared_ptr<OffloadWeights> file(new OffloadWeights);
    file->mFd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file->mFd < 0) {
        return errno == ENOENT ? State::Missing : State::Invalid;
    }
    struct stat info;
    uint8_t footer[kFooterSize];
    if (::fstat(file->mFd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < int64_t(kFooterSize) ||
        !readFullyAt(file->mFd, footer, sizeof(footer), info.st_size - kFooterSize)) {
        return State::Invalid;
    }
    if (memcmp(footer, kMagic, 8)) {
        return memcmp(footer, kLegacyMagic, 8) ? State::Invalid : State::Incompatible;
    }
    Cursor f{footer + 8, sizeof(footer) - 8};
    uint64_t indexSize, digest;
    if (!f.get(file->mModel) || !f.get(file->mSource) || !f.get(file->mLayout) || !f.get(file->mCursor) ||
        !f.get(indexSize) || !f.get(digest) || indexSize > kMaxIndex || indexSize > uint64_t(info.st_size) - kFooterSize ||
        file->mCursor != uint64_t(info.st_size) - kFooterSize - indexSize) {
        return State::Invalid;
    }
    std::vector<uint8_t> index(indexSize);
    if (!readFullyAt(file->mFd, index.data(), index.size(), file->mCursor) ||
        hash(footer, sizeof(footer) - 8, hash(index.data(), index.size())) != digest) {
        return State::Invalid;
    }
    Cursor c{index.data(), index.size()};
    uint64_t rawSize, rawCount, blockCount, bindingCount, quantCount;
    if (!c.get(file->mExperts) || !c.get(rawSize) || rawSize > INT64_MAX || !c.get(rawCount) ||
        rawCount > kMaxEntries ||
        !c.get(blockCount) || blockCount > kMaxEntries || !c.get(bindingCount) || bindingCount > kMaxEntries ||
        !c.get(quantCount) || quantCount > kMaxEntries) {
        return State::Invalid;
    }
    file->mStaticBlocks.resize(blockCount);
    file->mStaticBindings.resize(bindingCount);
    file->mQuantLayouts.resize(quantCount);
    for (auto& block : file->mStaticBlocks) {
        if (!c.get(block)) {
            return State::Invalid;
        }
    }
    for (auto& b : file->mStaticBindings) {
        if (!c.get(b.owner) || !c.get(b.slot) || !c.get(b.kind) || !c.get(b.block) ||
            !c.get(b.offset) || !c.get(b.size)) {
            return State::Invalid;
        }
    }
    for (auto& q : file->mQuantLayouts) {
        if (!c.get(q.owner) || !c.get(q.slot) || !c.get(q.inputChannels) || !c.get(q.bits) || !c.get(q.alphaCount) || !c.get(q.asymmetric)) {
            return State::Invalid;
        }
    }
    file->mRawSize = rawSize;
    for (uint64_t i = 0; i < rawCount; ++i) {
        uint64_t offset;
        Range range;
        if (!c.get(offset) || !c.get(range) || !file->mRaw.emplace(offset, range).second) {
            return State::Invalid;
        }
    }
    if (c.left || !file->validate(file->mCursor)) {
        return State::Invalid;
    }
    if (file->mModel != model || file->mLayout != layout || (source && file->mSource != source)) {
        return State::Incompatible;
    }
    file->mPath = path;
    result = std::move(file);
    return State::Ready;
}


namespace {
const char kExpertIndexMagic[8] = {'M', 'N', 'N', 'E', 'X', 'P', 'K', '1'};
// v2 stores record bounds and an opaque per-bank layout blob instead of a fixed set of
// quantization fields, so a writer is no longer limited to one backend's record shape.
const uint32_t kVersion = 2;
constexpr uint32_t kLayoutMetaMax = 4096;
constexpr uint32_t kBankNameMax = 4096;

template <typename T>
bool get(FileLoader& file, T& value) {
    return file.read(reinterpret_cast<char*>(&value), sizeof(T));
}
} // namespace

// Computes an FNV-1a fingerprint over an expert bank's source segment offsets and lengths.
uint64_t packedSegmentsHash(const IndexedLinearCommon::ExpertBankSource& desc) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    for (const auto& projection : desc.projections) {
        // Keep the original (offset, length) pairs in the on-disk fingerprint.
        mix(projection.offset);
        mix(projection.weightBytes);
        mix(projection.offset + projection.weightBytes);
        mix(projection.alphaBytes);
        mix(projection.offset + projection.weightBytes + projection.alphaBytes);
        mix(projection.biasBytes);
    }
    return h;
}

namespace {
template <typename T>
void appendPod(std::vector<uint8_t>& out, const T& value) {
    const auto* p = reinterpret_cast<const uint8_t*>(&value);
    out.insert(out.end(), p, p + sizeof(T));
}
} // namespace

// Serializes the packed expert bank directory into an on-disk index buffer.
static void packedSerializeIndex(const std::vector<PackedBank>& banks, std::vector<uint8_t>& out) {
    out.clear();
    out.insert(out.end(), reinterpret_cast<const uint8_t*>(kExpertIndexMagic),
               reinterpret_cast<const uint8_t*>(kExpertIndexMagic) + sizeof(kExpertIndexMagic));
    appendPod(out, kVersion);
    const uint32_t bankCount = static_cast<uint32_t>(banks.size());
    appendPod(out, bankCount);
    for (const auto& bank : banks) {
        const uint32_t nameLen = static_cast<uint32_t>(bank.name.size());
        appendPod(out, nameLen);
        if (nameLen > 0) {
            const auto* p = reinterpret_cast<const uint8_t*>(bank.name.data());
            out.insert(out.end(), p, p + nameLen);
        }
        appendPod(out, bank.experts);
        appendPod(out, bank.dataOffset);
        appendPod(out, bank.recordStride);
        const uint32_t metaLen = static_cast<uint32_t>(bank.layoutMeta.size());
        appendPod(out, metaLen);
        if (metaLen > 0) {
            out.insert(out.end(), bank.layoutMeta.begin(), bank.layoutMeta.end());
        }
    }
}

ErrorCode appendExpertIndex(OffloadWeights& weights, std::vector<PackedBank>& banks, OffloadWeights::Range& section) {
    if (banks.empty() || banks.size() > kMaxEntries) {
        return INVALID_VALUE;
    }
    for (const auto& bank : banks) {
        if (bank.name.empty() || bank.name.size() > kBankNameMax || bank.layoutMeta.size() > kLayoutMetaMax ||
            bank.experts <= 0 || bank.recordStride <= 0) {
            return INVALID_VALUE;
        }
    }
    std::vector<uint8_t> index;
    packedSerializeIndex(banks, index);
    uint64_t cursor = index.size();
    for (auto& bank : banks) {
        if (cursor > INT64_MAX || uint64_t(bank.recordStride) > (INT64_MAX - cursor) / bank.experts) {
            return INVALID_VALUE;
        }
        bank.dataOffset = cursor;
        cursor += uint64_t(bank.recordStride) * bank.experts;
    }
    packedSerializeIndex(banks, index);
    auto code = weights.append(index.data(), index.size(), &section);
    if (code == NO_ERROR) {
        section.size = cursor;
    }
    return code;
}

namespace {
// Parses and validates the packed expert bank directory from a file stream.
bool packedReadIndex(FileLoader& file, std::vector<PackedBank>& banks) {
    char magic[8];
    uint32_t version = 0, bankCount = 0;
    if (!file.read(magic, sizeof(magic)) || ::memcmp(magic, kExpertIndexMagic, sizeof(magic)) || !get(file, version) ||
        version != kVersion || !get(file, bankCount)) {
        return false;
    }
    banks.clear();
    if (bankCount == 0 || bankCount > kMaxEntries) {
        return false;
    }
    banks.reserve(bankCount);
    for (uint32_t i = 0; i < bankCount; ++i) {
        PackedBank bank;
        uint32_t nameLen = 0;
        uint32_t metaLen = 0;
        if (!get(file, nameLen) || nameLen == 0 || nameLen > kBankNameMax) {
            return false;
        }
        bank.name.resize(nameLen);
        if (nameLen && !file.read(&bank.name[0], nameLen)) {
            return false;
        }
        // Core checks only what it must honor to locate a record; layoutMeta stays opaque.
        if (!get(file, bank.experts) || !get(file, bank.dataOffset) || !get(file, bank.recordStride) ||
            !get(file, metaLen) || metaLen > kLayoutMetaMax || bank.experts <= 0 || bank.dataOffset < 0 ||
            bank.recordStride <= 0) {
            return false;
        }
        bank.layoutMeta.resize(metaLen);
        if (metaLen && !file.read(reinterpret_cast<char*>(bank.layoutMeta.data()), metaLen)) {
            return false;
        }
        banks.push_back(std::move(bank));
    }
    return true;
}

// Checks that all packed banks have unique names and non-overlapping in-bounds data ranges.
bool validateBankBounds(const std::vector<PackedBank>& banks, uint64_t indexEnd, uint64_t fileSize) {
    std::set<std::string> names;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto& bank : banks) {
        if (!names.insert(bank.name).second) {
            return false;
        }
        const uint64_t off = bank.dataOffset;
        const uint64_t stride = bank.recordStride;
        const uint64_t count = bank.experts;
        if (off < indexEnd || off > fileSize || count > (fileSize - off) / stride) {
            return false;
        }
        ranges.emplace_back(off, off + count * stride);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            return false;
        }
    }
    return true;
}
} // namespace

ExpertWeightReader::~ExpertWeightReader() {
    close();
}

// Closes the underlying file descriptor and clears loaded bank metadata.
void ExpertWeightReader::close() {
    mFileSize = mBase = 0;
    if (mFd >= 0) {
        ::close(mFd);
        mFd = -1;
    }

    mBanks.clear();
}

// Opens a packed expert weight region and loads its validated bank index.
bool ExpertWeightReader::open(const std::string& path, uint64_t base, uint64_t length, int sourceFd) {
    close();
    auto fail = [&](const char* reason) {
        MNN_ERROR("ExpertWeightReader: %s: %s\n", reason, path.c_str());
        close();
        return false;
    };
    if (base > INT64_MAX || length > uint64_t(INT64_MAX) - base || !length) {
        return fail("invalid expert region");
    }
    mFd = sourceFd >= 0 ? ::fcntl(sourceFd, F_DUPFD_CLOEXEC, 0) : ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat info{};
    if (mFd < 0 || ::fstat(mFd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size <= 0) {
        return fail("cannot open expert file");
    }
    if (base > uint64_t(info.st_size) || length > uint64_t(info.st_size) - base) {
        return fail("truncated expert region");
    }
    mBase = base;
    mFileSize = length;
    auto locator = FileLoader::registerReader(mFileSize, [this](uint8_t* dst, size_t left, int64_t pos) {
        return readFullyAt(mFd, dst, left, mBase + pos);
    });
    if (!locator) {
        return fail("cannot bind expert file");
    }
    FileLoader index(locator->c_str(), true);
    if (!packedReadIndex(index, mBanks) || !validateBankBounds(mBanks, index.position(), mFileSize)) {
        return fail("invalid expert index");
    }
    return true;
}

// Finds a packed bank entry by name.
const PackedBank* ExpertWeightReader::find(const std::string& name) const {
    for (const auto& bank : mBanks) {
        if (bank.name == name) {
            return &bank;
        }
    }
    return nullptr;
}

// Reads one expert's packed record into contiguous (pread) or scattered (preadv) slices.
bool ExpertWeightReader::readRecord(const PackedBank& bank, int expert, const RecordSlice* slices, int count) const {
    if (expert < 0 || expert >= bank.experts || bank.dataOffset < 0 || bank.recordStride <= 0 || slices == nullptr ||
        count <= 0 || count > kRecordSliceMax) {
        return false;
    }
    int64_t total = 0;
    for (int i = 0; i < count; ++i) {
        if (slices[i].dst == nullptr || slices[i].size <= 0 || slices[i].size > INT64_MAX - total) {
            return false;
        }
        total += slices[i].size;
    }
    if (total != bank.recordStride) {
        return false;
    }
    const uint64_t base = static_cast<uint64_t>(bank.dataOffset) +
                          static_cast<uint64_t>(expert) * static_cast<uint64_t>(bank.recordStride);
    if (base > mFileSize || static_cast<uint64_t>(total) > mFileSize - base) {
        return false;
    }
    // Writers normally target one contiguous buffer, so keep that case a single sequential read.
    bool contiguous = true;
    for (int i = 1; i < count; ++i) {
        if (static_cast<uint8_t*>(slices[i].dst) !=
            static_cast<uint8_t*>(slices[i - 1].dst) + slices[i - 1].size) {
            contiguous = false;
            break;
        }
    }
    if (mFd < 0) {
        return false;
    }
    if (contiguous) {
        return readFullyAt(mFd, slices[0].dst, static_cast<size_t>(total), mBase + base);
    }
    // Scatter-gather read for records whose destination ranges carry gaps between them.
    struct iovec iov[kRecordSliceMax];
    for (int i = 0; i < count; ++i) {
        iov[i].iov_base = slices[i].dst;
        iov[i].iov_len = static_cast<size_t>(slices[i].size);
    }
    int64_t got = 0;
    int iovIdx = 0;
    while (got < total) {
        const auto offset = off_t(mBase + base + static_cast<uint64_t>(got));
        ssize_t n;
#ifdef __APPLE__
        if (__builtin_available(iOS 14.0, macOS 11.0, tvOS 14.0, watchOS 7.0, *)) {
            n = ::preadv(mFd, iov + iovIdx, count - iovIdx, offset);
        } else {
            n = ::pread(mFd, iov[iovIdx].iov_base, iov[iovIdx].iov_len, offset);
        }
#else
        n = ::preadv(mFd, iov + iovIdx, count - iovIdx, offset);
#endif
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        got += n;
        ssize_t rem = n;
        while (iovIdx < count && rem > 0) {
            if (rem >= static_cast<ssize_t>(iov[iovIdx].iov_len)) {
                rem -= static_cast<ssize_t>(iov[iovIdx].iov_len);
                ++iovIdx;
            } else {
                iov[iovIdx].iov_base = static_cast<char*>(iov[iovIdx].iov_base) + rem;
                iov[iovIdx].iov_len -= static_cast<size_t>(rem);
                rem = 0;
            }
        }
    }
    return true;
}

// Toggles F_NOCACHE on the expert file descriptor when supported by the OS.
void ExpertWeightReader::setNoCache(bool enable) const {
#ifdef F_NOCACHE
    if (mFd >= 0) {
        ::fcntl(mFd, F_NOCACHE, enable ? 1 : 0);
    }
#else
    (void)enable;
#endif
}

namespace {
using WeightRange = OffloadWeights::Range;
using ExternalSizes = flatbuffers::Vector<int64_t>;

// Track references, not just occupied intervals. One successfully rearranged
// consumer must not remove a range still needed by another consumer.
bool collectExternalRanges(const Net* net, std::vector<WeightRange>& replaceable, std::vector<WeightRange>& raw) {
    auto add = [](std::vector<WeightRange>& ranges, const ExternalSizes* sizes, size_t first, size_t last) {
        if (!sizes || !sizes->size()) {
            return true;
        }
        int64_t begin = sizes->Get(0), end = begin;
        if (begin < 0 || sizes->size() < first || last > sizes->size() || first > last) {
            return false;
        }
        for (size_t i = 1; i < last; ++i) {
            const auto length = sizes->Get(i);
            if (length < 0 || end > INT64_MAX - length) {
                return false;
            }
            end += length;
            if (i < first) {
                begin = end;
            }
        }
        if (end > begin) {
            ranges.emplace_back(begin, end - begin);
        }
        return true;
    };
    auto addRaw = [&](const ExternalSizes* sizes) { return !sizes || add(raw, sizes, 1, sizes->size()); };
    auto addConv = [&](const Convolution2D* conv, bool expert) {
        const auto* sizes = conv->external();
        if (!sizes || !sizes->size()) {
            return true;
        }
        const auto* q = conv->quanParameter();
        if (!expert && q && (conv->sparseParameter() || q->scaleIn() != 0)) {
            return addRaw(sizes);
        }
        const size_t split = expert ? 4 : (q && q->type() != 8 ? 3 : 2);
        return add(replaceable, sizes, 1, split) && add(raw, sizes, split, sizes->size());
    };
    if (!net->oplists()) {
        return false;
    }
    for (const auto* op : *net->oplists()) {
        switch (op->main_type()) {
            case OpParameter_Convolution2D:
                if (!addConv(op->main_as_Convolution2D(), false)) {
                    return false;
                }
                break;
            case OpParameter_IndexedLinearParam: {
                const auto* linears = op->main_as_IndexedLinearParam()->linears();
                if (linears) {
                    for (const auto* conv : *linears) {
                        if (!addConv(conv, true)) {
                            return false;
                        }
                    }
                }
                break;
            }
            case OpParameter_FusedLinearParam: {
                const auto* fused = op->main_as_FusedLinearParam();
                if (fused->ln() && !addRaw(fused->ln()->external())) {
                    return false;
                }
                if (fused->convs()) {
                    for (const auto* conv : *fused->convs()) {
                        if (!addConv(conv, false)) {
                            return false;
                        }
                    }
                }
                break;
            }
            case OpParameter_Blob:
                if (!addRaw(op->main_as_Blob()->external())) {
                    return false;
                }
                break;
            case OpParameter_Scale:
                if (!addRaw(op->main_as_Scale()->external())) {
                    return false;
                }
                break;
            case OpParameter_LayerNorm:
                if (!addRaw(op->main_as_LayerNorm()->external())) {
                    return false;
                }
                break;
            case OpParameter_GroupNorm:
                if (!addRaw(op->main_as_GroupNorm()->external())) {
                    return false;
                }
                break;
            case OpParameter_Convolution3D:
                if (!addRaw(op->main_as_Convolution3D()->external())) {
                    return false;
                }
                break;
            default:
                break;
        }
    }
    if (net->extraTensorDescribe()) {
        for (const auto* desc : *net->extraTensorDescribe()) {
            if (desc->blob() && !addRaw(desc->blob()->external())) {
                return false;
            }
        }
    }
    return true;
}

// Moves candidate ranges that were not fully replaced into the required raw list.
void retainUnreplacedRanges(const std::vector<WeightRange>& candidates,
                            const std::vector<WeightRange>& replaced,
                            std::vector<WeightRange>& raw) {
    std::map<std::pair<uint64_t, uint64_t>, size_t> saved;
    for (const auto& range : replaced) {
        ++saved[{range.offset, range.size}];
    }
    for (const auto& range : candidates) {
        auto& consumers = saved[{range.offset, range.size}];
        if (consumers) {
            --consumers;
        } else {
            raw.push_back(range);
        }
    }
}

} // namespace

uint8_t WeightStreamingPolicy::policyId = 0;

// Records the first streaming failure thread-safely.
void WeightStreamingPolicy::fail(ErrorCode code, const std::string& bank, const std::string& stage) {
    std::lock_guard<std::mutex> lock(mMutex);
    if (mFailure.code == NO_ERROR) {
        mFailure.code = code;
        mFailure.bank = bank;
        mFailure.stage = stage;
    }
}

// Returns the recorded streaming failure state thread-safely.
WeightStreamingPolicy::Failure WeightStreamingPolicy::failure() const {
    std::lock_guard<std::mutex> lock(mMutex);
    return mFailure;
}

ErrorCode ExpertOffloadLoader::queryLayout(const RuntimeInfo& runtimes, const BackendConfig& config,
                                           ExpertWeightLayout& layout) {
    // Only the primary runtime can opt in. Never use the backup runtime for strict offload.
    layout = {};
    const auto primary = runtimes.first.begin();
    return primary == runtimes.first.end() || !primary->second ? NOT_SUPPORT
        : primary->second->onGetExpertWeightLayout(config, layout);
}

// Opens a reusable offload artifact or initializes a new build session from the model graph.
std::unique_ptr<WeightStreamingPolicy> ExpertOffloadLoader::open(const OffloadSpec& spec, const RuntimeInfo& runtimes,
                                                               const BackendConfig& config, ErrorCode& error) {
    ExpertWeightLayout layout;
    error = queryLayout(runtimes, config, layout);
    if (error != NO_ERROR) {
        return nullptr;
    }
    error = NO_EXECUTION;
    if (spec.config.ioThreads > 64) {
        MNN_ERROR("Expert IO thread count cannot exceed 64.\n");
        error = INVALID_VALUE;
        return nullptr;
    }
    if (!spec.graphBytes || !spec.graphSize) {
        return nullptr;
    }
    flatbuffers::Verifier verifier(spec.graphBytes, spec.graphSize);
    if (!VerifyNetBuffer(verifier)) {
        return nullptr;
    }
    const auto* net = GetNet(spec.graphBytes);
    if (net->subgraphs() && net->subgraphs()->size()) {
        MNN_ERROR("Llm: expert offload does not support model subgraphs\n");
        error = NOT_SUPPORT;
        return nullptr;
    }
    std::vector<WeightRange> rawCandidates, requiredRaw;
    if (!collectExternalRanges(net, rawCandidates, requiredRaw)) {
        return nullptr;
    }
    for (const auto* op : *net->oplists()) {
        if (op->externalPath() && op->externalPath()->size()) {
            MNN_ERROR("Llm: expert offload requires the main weight resource; explicit locator on op '%s'\n",
                      op->name() ? op->name()->c_str() : "");
            error = NOT_SUPPORT;
            return nullptr;
        }
    }
    if (spec.extraRawSize > 0) {
        requiredRaw.emplace_back(spec.extraRawOffset, spec.extraRawSize);
    }
    const auto modelIdentity = OffloadWeights::hash(spec.graphBytes, spec.graphSize);
    uint64_t sourceIdentity = 0;
    if (!OffloadWeights::sourceVersion(spec.sourcePath, spec.sourceOffset, spec.sourceLength, sourceIdentity)) {
        error = FILE_OPEN_FAILED;
        MNN_ERROR("Llm: failed to inspect source weight metadata: %s\n", spec.sourcePath.c_str());
        return nullptr;
    }
    std::shared_ptr<OffloadWeights> artifact;
    // Layout IDs are local to a backend. Never overwrite another backend's only copy of the weights.
    auto path = spec.artifactPath;
    if (!layout.useLegacyPath) {
        path += "." + std::to_string(runtimes.first.begin()->first) + (layout.mapStaticWeights ? ".static" : ".experts");
    }
    switch (OffloadWeights::open(path, modelIdentity, layout.id, artifact, sourceIdentity)) {
        case OffloadWeights::State::Ready:
            for (const auto& range : requiredRaw) {
                if (!artifact->hasRaw(range.offset, range.size)) {
                    error = INVALID_VALUE;
                    return nullptr;
                }
            }
            break;
        case OffloadWeights::State::Missing:
        case OffloadWeights::State::Incompatible:
            if (!sourceIdentity) {
                error = FILE_NOT_EXIST;
                MNN_ERROR("Llm: original weights required to create expert offload artifact: %s\n",
                          spec.sourcePath.c_str());
                return nullptr;
            }
            artifact = OffloadWeights::create(path, modelIdentity, layout.id, sourceIdentity, spec.sourceFilePath);
            if (!artifact) {
                error = FILE_CREATE_FAILED;
                MNN_ERROR("Llm: cannot create expert offload artifact: %s\n", path.c_str());
                return nullptr;
            }
            break;
        case OffloadWeights::State::Invalid:
            error = INVALID_VALUE;
            MNN_ERROR("Llm: invalid expert offload artifact: %s\n", path.c_str());
            return nullptr;
    }
    // Register once so the graph and its clones keep a stable locator through sealing.
    std::unique_ptr<WeightStreamingPolicy> domain(new WeightStreamingPolicy(spec.config, artifact, layout.mapStaticWeights));
    domain->rawSource = FileLoader::registerReader(artifact->rawSize(),
        [artifact](uint8_t* bytes, size_t size, int64_t offset) {
            return artifact->readRaw(bytes, size, offset);
        });
    if (!domain->rawSource) {
        error = FILE_OPEN_FAILED;
        return nullptr;
    }
    if (artifact->building()) {
        mSourceIdentity = sourceIdentity;
        mSourcePath = spec.sourcePath;
        mSourceOffset = spec.sourceOffset;
        mSourceLength = spec.sourceLength;
        mRawCandidates = std::move(rawCandidates);
        mRequiredRaw = std::move(requiredRaw);
    }
    error = NO_ERROR;
    return domain;
}

// Seal in place without invalidating the graph, expert arena or external locator.
ErrorCode ExpertOffloadLoader::finalize(WeightStreamingPolicy& policy) {
    if (!mSourceIdentity || !policy.weights->building() || !policy.resource) {
        return INVALID_VALUE;
    }
    auto replaced = std::move(policy.resource->replacedRanges);
    retainUnreplacedRanges(mRawCandidates, replaced, mRequiredRaw);
    auto code = policy.weights->addRaw(replaced, mRequiredRaw);
    if (code != NO_ERROR) {
        return code;
    }
    for (const auto& range : mRequiredRaw) {
        if (!policy.weights->hasRaw(range.offset, range.size)) {
            return INVALID_VALUE;
        }
    }
    std::vector<WeightRange>().swap(mRawCandidates);
    std::vector<WeightRange>().swap(mRequiredRaw);
    // Seal only after all checks pass. An unsealed file cannot be published.
    return policy.weights->seal();
}

// Called after the graph, clones and generation strategy have all loaded successfully.
ErrorCode ExpertOffloadLoader::publish(const WeightStreamingPolicy& policy) {
    if (!mSourceIdentity || policy.weights->building()) {
        return INVALID_VALUE;
    }
    uint64_t current = 0;
    if (!OffloadWeights::sourceVersion(mSourcePath, mSourceOffset, mSourceLength, current) ||
        current != mSourceIdentity) {
        MNN_ERROR("Llm: original weights changed during expert offload conversion\n");
        return INPUT_DATA_ERROR;
    }
    const auto code = policy.weights->publish();
    if (code != NO_ERROR) {
        MNN_ERROR("Llm: failed to publish expert offload artifact (%d): %s\n", code,
                  policy.weights->path().c_str());
        return code;
    }
    return NO_ERROR;
}

} // namespace MNN
#endif
