#include "HexagonWeightCache.hpp"

#include "core/MNNFileUtils.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace MNN {

namespace {

static constexpr uint32_t kCacheMagic = 0x43575848u; // "HXWC"
static constexpr uint32_t kCacheVersion = 1u;
static constexpr uint32_t kMaxCacheEntries = 65536u;
static constexpr const char* kCacheFileName = "hexagon.weight";

static void hashKey128(const std::string& key, uint64_t& hi, uint64_t& lo) {
    uint64_t h1 = 14695981039346656037ULL;
    for (unsigned char c : key) {
        h1 ^= c;
        h1 *= 1099511628211ULL;
    }
    uint64_t h2 = 0x9e3779b97f4a7c15ULL ^ (uint64_t)key.size();
    for (size_t i = key.size(); i > 0; --i) {
        h2 ^= (unsigned char)key[i - 1];
        h2 *= 1099511628211ULL;
    }
    hi = h1;
    lo = h2;
}

static uint32_t fnv1a32(const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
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

static bool pwriteExact(int fd, const uint8_t* src, uint64_t bytes, uint64_t offset) {
    uint64_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pwrite(fd, src + done, (size_t)(bytes - done), (off_t)(offset + done));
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

static bool keyLess(uint64_t aHi, uint64_t aLo, uint64_t bHi, uint64_t bLo) {
    return aHi != bHi ? aHi < bHi : aLo < bLo;
}

} // namespace

HexagonWeightCache::~HexagonWeightCache() {
    std::lock_guard<std::mutex> lock(mMutex);
    flushLocked();
    closeReadLocked();
}

void HexagonWeightCache::closeReadLocked() {
    if (mReadFd >= 0) {
        ::close(mReadFd);
        mReadFd = -1;
    }
    mReadLoaded = false;
    mReadIndexOffset = 0;
    mReadEntries.clear();
}

void HexagonWeightCache::ensureDirLocked(const std::string& dir) {
    if (mDir == dir) {
        return;
    }
    flushLocked();
    closeReadLocked();
    mDir = dir;
    mFinalPath = MNNFilePathConcat(dir, kCacheFileName);
    mWriteFailed = false;
}

void HexagonWeightCache::loadReadIndexLocked() {
    if (mReadLoaded || mFinalPath.empty()) {
        return;
    }
    mReadLoaded = true;
    int fd = ::open(mFinalPath.c_str(), O_RDONLY);
    if (fd < 0) {
        return;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(FileHeader)) {
        ::close(fd);
        return;
    }
    const uint64_t fileSize = (uint64_t)st.st_size;
    FileHeader hdr;
    if (!preadExact(fd, reinterpret_cast<uint8_t*>(&hdr), sizeof(hdr), 0) || hdr.magic != kCacheMagic ||
        hdr.version != kCacheVersion || hdr.entryCount == 0 || hdr.entryCount > kMaxCacheEntries ||
        hdr.indexOffset < sizeof(FileHeader) || hdr.indexOffset > fileSize) {
        ::close(fd);
        return;
    }
    const uint64_t indexBytes = (uint64_t)hdr.entryCount * sizeof(IndexEntry);
    if (indexBytes != fileSize - hdr.indexOffset) {
        ::close(fd);
        return;
    }
    std::vector<IndexEntry> entries(hdr.entryCount);
    if (!preadExact(fd, reinterpret_cast<uint8_t*>(entries.data()), indexBytes, hdr.indexOffset) ||
        fnv1a32(entries.data(), (size_t)indexBytes) != hdr.indexHash) {
        ::close(fd);
        return;
    }
    for (const auto& e : entries) {
        if (e.offset < sizeof(FileHeader) || e.offset > hdr.indexOffset || e.totalBytes > hdr.indexOffset - e.offset) {
            ::close(fd);
            return;
        }
    }
    std::sort(entries.begin(), entries.end(),
              [](const IndexEntry& a, const IndexEntry& b) { return keyLess(a.keyHi, a.keyLo, b.keyHi, b.keyLo); });
    mReadFd = fd;
    mReadIndexOffset = hdr.indexOffset;
    mReadEntries = std::move(entries);
}

bool HexagonWeightCache::read(const std::string& dir, const std::string& key, void* headerOut, size_t headerSize,
                              const std::function<bool(uint64_t payloadBytes, uint8_t*& dst1, uint64_t& len1,
                                                       uint8_t*& dst2, uint64_t& len2)>& preparePayload) {
    if (dir.empty() || key.empty() || headerOut == nullptr || headerSize == 0) {
        return false;
    }
    uint64_t keyHi = 0, keyLo = 0;
    hashKey128(key, keyHi, keyLo);

    std::lock_guard<std::mutex> lock(mMutex);
    ensureDirLocked(dir);
    loadReadIndexLocked();
    if (mReadFd < 0 || mReadEntries.empty()) {
        return false;
    }
    auto it = std::lower_bound(mReadEntries.begin(), mReadEntries.end(), std::make_pair(keyHi, keyLo),
                               [](const IndexEntry& e, const std::pair<uint64_t, uint64_t>& k) {
                                   return keyLess(e.keyHi, e.keyLo, k.first, k.second);
                               });
    if (it == mReadEntries.end() || it->keyHi != keyHi || it->keyLo != keyLo) {
        return false;
    }
    if (it->totalBytes < headerSize) {
        return false;
    }
    if (!preadExact(mReadFd, static_cast<uint8_t*>(headerOut), headerSize, it->offset)) {
        return false;
    }
    const uint64_t payloadBytes = it->totalBytes - headerSize;
    uint8_t* dst1 = nullptr;
    uint64_t len1 = 0;
    uint8_t* dst2 = nullptr;
    uint64_t len2 = 0;
    if (!preparePayload(payloadBytes, dst1, len1, dst2, len2)) {
        return false;
    }
    if (len1 > payloadBytes || len2 != payloadBytes - len1) {
        return false;
    }
    uint64_t pos = it->offset + headerSize;
    if (len1 > 0 && (dst1 == nullptr || !preadExact(mReadFd, dst1, len1, pos))) {
        return false;
    }
    pos += len1;
    if (len2 > 0 && (dst2 == nullptr || !preadExact(mReadFd, dst2, len2, pos))) {
        return false;
    }
    return true;
}

bool HexagonWeightCache::beginWriteLocked() {
    if (mWriteFd >= 0) {
        return true;
    }
    if (mWriteFailed || mFinalPath.empty()) {
        return false;
    }
    if (!MNNCreateDir(mDir.c_str())) {
        mWriteFailed = true;
        return false;
    }
    static std::atomic<uint64_t> tmpSeq{0};
    const uint64_t seq = tmpSeq.fetch_add(1, std::memory_order_relaxed);
    mTmpPath = mFinalPath + ".tmp." + std::to_string((long)::getpid()) + "." + std::to_string((unsigned long long)seq);
    int fd = ::open(mTmpPath.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) {
        mWriteFailed = true;
        return false;
    }
    FileHeader placeholder;
    ::memset(&placeholder, 0, sizeof(placeholder));
    if (!writeExact(fd, reinterpret_cast<const uint8_t*>(&placeholder), sizeof(placeholder))) {
        ::close(fd);
        ::unlink(mTmpPath.c_str());
        mTmpPath.clear();
        mWriteFailed = true;
        return false;
    }
    mWriteFd = fd;
    mHasPendingWrite.store(true, std::memory_order_release);
    mWriteOffset = sizeof(FileHeader);
    mWriteEntries.clear();

    // Preserve any existing valid records when a second module shares the same cache dir.
    loadReadIndexLocked();
    if (mReadFd >= 0 && mReadIndexOffset > sizeof(FileHeader) && !mReadEntries.empty()) {
        const uint64_t copyBytes = mReadIndexOffset - sizeof(FileHeader);
        std::vector<uint8_t> buf((size_t)std::min<uint64_t>(copyBytes, 1u << 20));
        uint64_t done = 0;
        bool ok = true;
        while (ok && done < copyBytes) {
            const uint64_t step = std::min<uint64_t>(buf.size(), copyBytes - done);
            ok = preadExact(mReadFd, buf.data(), step, sizeof(FileHeader) + done) &&
                 writeExact(mWriteFd, buf.data(), step);
            done += step;
        }
        if (ok) {
            mWriteOffset = mReadIndexOffset;
            mWriteEntries = mReadEntries;
        } else {
            abortWriteLocked();
            mWriteFailed = true;
            return false;
        }
    }
    return true;
}

void HexagonWeightCache::abortWriteLocked() {
    if (mWriteFd >= 0) {
        ::close(mWriteFd);
        mWriteFd = -1;
    }
    mHasPendingWrite.store(false, std::memory_order_release);
    if (!mTmpPath.empty()) {
        ::unlink(mTmpPath.c_str());
        mTmpPath.clear();
    }
    mWriteOffset = 0;
    mWriteEntries.clear();
}

void HexagonWeightCache::write(const std::string& dir, const std::string& key, const void* header, size_t headerSize,
                               const void* data1, uint64_t len1, const void* data2, uint64_t len2) {
    if (dir.empty() || key.empty() || header == nullptr || headerSize == 0) {
        return;
    }
    uint64_t keyHi = 0, keyLo = 0;
    hashKey128(key, keyHi, keyLo);

    std::lock_guard<std::mutex> lock(mMutex);
    ensureDirLocked(dir);
    if (!beginWriteLocked()) {
        return;
    }
    if (mWriteEntries.size() >= kMaxCacheEntries) {
        return;
    }
    const uint64_t recordOffset = mWriteOffset;
    bool ok = writeExact(mWriteFd, static_cast<const uint8_t*>(header), headerSize);
    if (ok && len1 > 0) {
        ok = data1 != nullptr && writeExact(mWriteFd, static_cast<const uint8_t*>(data1), len1);
    }
    if (ok && len2 > 0) {
        ok = data2 != nullptr && writeExact(mWriteFd, static_cast<const uint8_t*>(data2), len2);
    }
    if (!ok) {
        abortWriteLocked();
        mWriteFailed = true;
        return;
    }
    const uint64_t totalBytes = (uint64_t)headerSize + len1 + len2;
    mWriteOffset += totalBytes;

    // Replace existing index slot if the same key was already staged/copied.
    for (auto& e : mWriteEntries) {
        if (e.keyHi == keyHi && e.keyLo == keyLo) {
            e.offset = recordOffset;
            e.totalBytes = totalBytes;
            return;
        }
    }
    IndexEntry entry;
    entry.keyHi = keyHi;
    entry.keyLo = keyLo;
    entry.offset = recordOffset;
    entry.totalBytes = totalBytes;
    mWriteEntries.push_back(entry);
}

void HexagonWeightCache::flush() {
    if (!mHasPendingWrite.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    flushLocked();
}

void HexagonWeightCache::flushLocked() {
    if (mWriteFd < 0) {
        return;
    }
    if (mWriteEntries.empty()) {
        abortWriteLocked();
        return;
    }
    std::sort(mWriteEntries.begin(), mWriteEntries.end(),
              [](const IndexEntry& a, const IndexEntry& b) { return keyLess(a.keyHi, a.keyLo, b.keyHi, b.keyLo); });
    const uint64_t indexOffset = mWriteOffset;
    const uint64_t indexBytes = (uint64_t)mWriteEntries.size() * sizeof(IndexEntry);
    FileHeader hdr;
    hdr.magic = kCacheMagic;
    hdr.version = kCacheVersion;
    hdr.indexOffset = indexOffset;
    hdr.entryCount = (uint32_t)mWriteEntries.size();
    hdr.indexHash = fnv1a32(mWriteEntries.data(), (size_t)indexBytes);

    bool ok = writeExact(mWriteFd, reinterpret_cast<const uint8_t*>(mWriteEntries.data()), indexBytes) &&
              pwriteExact(mWriteFd, reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr), 0) && ::fsync(mWriteFd) == 0;
    ok = (::close(mWriteFd) == 0) && ok;
    mWriteFd = -1;
    mHasPendingWrite.store(false, std::memory_order_release);

    if (ok && ::rename(mTmpPath.c_str(), mFinalPath.c_str()) == 0) {
        mTmpPath.clear();
        mWriteOffset = 0;
        mWriteEntries.clear();
        // Refresh reader on next lookup so subsequent ops hit the newly sealed file.
        closeReadLocked();
    } else {
        ::unlink(mTmpPath.c_str());
        mTmpPath.clear();
        mWriteOffset = 0;
        mWriteEntries.clear();
    }
}

} // namespace MNN
