#ifndef HEXAGON_WEIGHT_CACHE_HPP
#define HEXAGON_WEIGHT_CACHE_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace MNN {

// Single-file append-and-atomic-rename weight cache (<weightMemoryPath>/hexagon.weight)
// shared by HexagonConvolution (HXW2) and HexagonIndexedLinear (HXM2).
// Avoids per-op file creation and per-op fsync while remaining crash-safe: readers validate
// file size, header magic/version, and trailer index hash; writers stage into a temp file
// and seal with a single fsync + atomic rename on flush().
class HexagonWeightCache {
public:
    HexagonWeightCache() = default;
    ~HexagonWeightCache();

    HexagonWeightCache(const HexagonWeightCache&) = delete;
    HexagonWeightCache& operator=(const HexagonWeightCache&) = delete;

    // Look up `key` in `<dir>/hexagon.weight`. Reads `headerSize` bytes into `headerOut`,
    // invokes `preparePayload(payloadBytes, dst1, len1, dst2, len2)` to validate the header and
    // allocate rpcmem targets (with `len1 + len2 == payloadBytes`), then preads payload directly.
    bool read(const std::string& dir, const std::string& key, void* headerOut, size_t headerSize,
              const std::function<bool(uint64_t payloadBytes, uint8_t*& dst1, uint64_t& len1, uint8_t*& dst2,
                                       uint64_t& len2)>& preparePayload);

    // Append one record (`header` + `data1` [+ `data2`]) to the staged single-file cache in `dir`.
    void write(const std::string& dir, const std::string& key, const void* header, size_t headerSize, const void* data1,
               uint64_t len1, const void* data2 = nullptr, uint64_t len2 = 0);

    // Finalize staged writes with one fsync + atomic rename. Fast no-op if nothing was staged.
    void flush();

private:
    struct FileHeader {
        uint32_t magic;
        uint32_t version;
        uint64_t indexOffset;
        uint32_t entryCount;
        uint32_t indexHash;
    };
    struct IndexEntry {
        uint64_t keyHi;
        uint64_t keyLo;
        uint64_t offset;
        uint64_t totalBytes;
    };
    static_assert(sizeof(FileHeader) == 24, "HexagonWeightCache FileHeader size mismatch");
    static_assert(sizeof(IndexEntry) == 32, "HexagonWeightCache IndexEntry size mismatch");

    void ensureDirLocked(const std::string& dir);
    void loadReadIndexLocked();
    void closeReadLocked();
    bool beginWriteLocked();
    void abortWriteLocked();
    void flushLocked();

    std::mutex mMutex;
    std::string mDir;
    std::string mFinalPath;

    int mReadFd = -1;
    bool mReadLoaded = false;
    uint64_t mReadIndexOffset = 0;
    std::vector<IndexEntry> mReadEntries; // sorted by (keyHi, keyLo)

    int mWriteFd = -1;
    std::atomic<bool> mHasPendingWrite{false};
    bool mWriteFailed = false;
    std::string mTmpPath;
    uint64_t mWriteOffset = 0;
    std::vector<IndexEntry> mWriteEntries;
};

} // namespace MNN

#endif // HEXAGON_WEIGHT_CACHE_HPP
