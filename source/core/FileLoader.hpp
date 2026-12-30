//
//  FileLoader.hpp
//  MNN
//
//  Created by MNN on 2019/07/04.
//  Copyright © 2018, Alibaba Group Holding Limited
//
#ifndef MNN_FileLoader_hpp
#define MNN_FileLoader_hpp
#include <cstdint>
#include <cstring>
#include <vector>
#include <mutex>
#include <string>
#include <functional>
#include <memory>

#include "core/AutoStorage.h"
namespace MNN {

class BaseLoader {
public:
    BaseLoader() = default;
    virtual ~BaseLoader() = default;
    virtual bool read(char* buffer, int64_t size) = 0;
};

class MNN_PUBLIC FileLoader : public BaseLoader {
public:
    FileLoader(const char* file, bool init = false);

    ~FileLoader();

    bool read();

    static bool write(const char* filePath, std::pair<const void*, size_t> cacheInfo);

    // The returned locator preserves bounds when an external op reopens path().
    static std::string fileRegion(const std::string& file, int64_t offset, int64_t length);
    static bool isFileRegion(const std::string& file);

    // Retain the returned locator while readers may reopen it.
    // Filters receive absolute file offsets and may run concurrently.
    using ReadFilter = std::function<bool(uint8_t*, size_t, int64_t)>;
    static std::shared_ptr<const std::string> registerFile(const std::string& file, ReadFilter filter);
#ifdef MNN_EXPERT_STREAMING
    // A bounded source backed by a reader, not by an independently openable file.
    static std::shared_ptr<const std::string> registerReader(int64_t length, ReadFilter reader);
#endif

    bool valid() const { return mFile != nullptr || mVirtual; }
    inline size_t size() const { return mTotalSize; }
    int64_t contentSize();
    inline std::string path() const { return mFilePath; }

    bool merge(AutoStorage<uint8_t>& buffer);

    int offset(int64_t offset);

    bool read(char* buffer, int64_t size);

#ifdef MNN_EXPERT_STREAMING
    // Bytes readable from offset 0: the region length, else the file length; -1 when closed.
    int64_t limit();
    int64_t position() const { return mPosition; }
#endif

private:
    struct ReadSource;
    static std::shared_ptr<const std::string> registerSource(std::shared_ptr<ReadSource> source);
    size_t readBytes(void* buffer, size_t size, bool& error);
    std::shared_ptr<ReadSource> mSource;
    void _init();
    std::vector<std::pair<size_t, void*>> mBlocks;
    FILE* mFile                 = nullptr;
    static const int gCacheSize = 4096;
    size_t mTotalSize           = 0;
    std::string mFilePath;
    bool mInited = false;
#ifdef MNN_EXPERT_STREAMING
    bool mVirtual = false;
#else
    static constexpr bool mVirtual = false;
#endif
    int64_t mRegionOffset = 0;
    int64_t mRegionLength = -1;
    int64_t mPosition = 0;
    int64_t mContentSize = -1;
};

class MemoryLoader : public BaseLoader {
public:
    MemoryLoader(unsigned char* ptr, size_t size = SIZE_MAX) : buffer_(ptr), remain_(size) {}
    virtual bool read(char *dst, int64_t size) override {
        if (nullptr == buffer_ || size < 0 || static_cast<uint64_t>(size) > remain_) {
            return false;
        }
        if (size > 0) {
            ::memcpy(dst, buffer_, static_cast<size_t>(size));
            buffer_ += size;
            remain_ -= static_cast<size_t>(size);
        }
        return true;
    }
private:
    unsigned char* buffer_ = nullptr;
    size_t remain_ = 0;
};
} // namespace MNN
#endif
