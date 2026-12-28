//
//  MmapPool.cpp
//  MNN
//
//  Created by MNN on 2025/12/02.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "backend/opencl/core/MmapPool.hpp"
#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif
namespace MNN {
namespace OpenCL {
// only support static memory
OpenCLMmapAllocator::OpenCLMmapAllocator(const char* dirName, const char* prefix, const char* posfix, bool autoRemove) {
    if (nullptr != dirName) {
        mFileName = dirName;
        if (!MNNCreateDir(dirName)) {
            MNN_ERROR("%s not exist\n", dirName);
        }
    }
    if (nullptr != prefix) {
        mPrefix = prefix;
    }
    if (nullptr != posfix) {
        mPosfix = posfix;
    }
    mRemove = autoRemove;
}

std::string OpenCLMmapAllocator::onAlloc(size_t size) {
    MNN_ASSERT(size > 0);
    std::string name = mPrefix + std::to_string(mAllocTimes) + "." + mPosfix;
    std::string fileName = MNNFilePathConcat(mFileName, name);
    file_t file;
    if (MNNFileExist(fileName.c_str())) {
        file = MNNOpenFile(fileName.c_str(), MNN_FILE_READ | MNN_FILE_WRITE);
        if (file == INVALID_FILE) {
            MNN_ERROR("Open mmap file failed for %s\n", fileName.c_str());
            return "";
        }
        if (MNNGetFileSize(file) < size) {
            auto code = MNNSetFileSize(file, size);
            if (NO_ERROR != code) {
                MNN_ERROR("Grow mmap cache file size %zu error= %d\n", size, code);
                MNNCloseFile(file);
                return "";
            }
        }
    } else {
        file = MNNCreateFile(fileName.c_str());
        if (file == INVALID_FILE) {
            MNN_ERROR("Create mmap file failed for %s\n", fileName.c_str());
            return "";
        }
        auto code = MNNSetFileSize(file, size);
        if (NO_ERROR != code) {
            MNN_ERROR("Set File size %zu error= %d\n", size, code);
            MNNCloseFile(file);
            return "";
        }
    }
    auto ptr = MNNMmapFile(file, size);
    if (ptr == nullptr) {
        MNN_ERROR("MmapFile failed for %s\n", fileName.c_str());
        MNNCloseFile(file);
        return "";
    }
    mCache.insert(std::make_pair(fileName, std::make_tuple(file, size, (char*)ptr)));
    mAllocTimes++;
    return fileName;
}
char* OpenCLMmapAllocator::dataPtr(const std::string& fileName, size_t offset, size_t size) {
    auto iter = mCache.find(fileName);
    if (iter == mCache.end()) {
        return nullptr;
    }
    const size_t total = std::get<1>(iter->second);
    if (offset > total || size > total - offset) {
        return nullptr;
    }
    return std::get<2>(iter->second) + offset;
}
void OpenCLMmapAllocator::dropPages(const std::string& fileName, size_t offset, size_t size) {
#if !defined(_WIN32) && defined(MADV_DONTNEED)
    auto iter = mCache.find(fileName);
    static const size_t pageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    if (iter == mCache.end() || pageSize == 0 || size < pageSize) {
        return;
    }
    auto ptr = std::get<2>(iter->second);
    const uintptr_t base = reinterpret_cast<uintptr_t>(ptr + offset);
    const uintptr_t start = (base + pageSize - 1) & ~(pageSize - 1);
    const uintptr_t end = (base + size) & ~(pageSize - 1);
    if (end > start) {
        ::madvise(reinterpret_cast<void*>(start), end - start, MADV_DONTNEED);
    }
#else
    (void)fileName;
    (void)offset;
    (void)size;
#endif
}
void OpenCLMmapAllocator::read(const std::string &fileName, size_t offset, size_t size, void* buffer){
    auto iter = mCache.find(fileName);
    if (iter == mCache.end()) {
        MNN_ASSERT(false);
        MNN_ERROR("Invalid mmap for OpenCLMmapAllocator\n");
        return;
    }
    auto ptr = std::get<2>(iter->second);
    ::memcpy(buffer, ptr + offset, size);
    dropPages(fileName, offset, size);
}
void OpenCLMmapAllocator::write(const std::string &fileName, size_t offset, size_t size, void* buffer){
    auto iter = mCache.find(fileName);
    if (iter == mCache.end()) {
        MNN_ASSERT(false);
        MNN_ERROR("Invalid unMmap for OpenCLMmapAllocator\n");
        return;
    }
    auto ptr = std::get<2>(iter->second);
    ::memcpy(ptr + offset, buffer, size);
}
void OpenCLMmapAllocator::sync(bool writeMarker) {
    for (auto& iter : mCache) {
        if (MNNUnmapFile(std::get<2>(iter.second), std::get<1>(iter.second)) != NO_ERROR) {
            writeMarker = false;
        }
    }
    if (mRemove || !writeMarker || mCache.empty()) {
        return;
    }
    auto fileName = MNNFilePathConcat(mFileName, mPrefix + "sync." + mPosfix);
    auto file = MNNCreateFile(fileName.c_str());
    if (file == INVALID_FILE) {
        return;
    }
    auto size = std::get<1>(mCache.begin()->second);
    auto written = MNNWriteFile(file, &size, sizeof(size));
    if (MNNCloseFile(file) != NO_ERROR || written != sizeof(size)) {
        MNNRemoveFile(fileName.c_str());
        MNN_ERROR("Failed to write OpenCL mmap sync marker\n");
    }
}

std::shared_ptr<cl::Buffer> MmapPool::allocBuffer(size_t size, bool separate) {
    if (!separate) {
        auto iter = mFreeBufferList.lower_bound(size);
        if (iter != mFreeBufferList.end()) {
            auto buffer = iter->second->buffer;
            mFreeBufferList.erase(iter);
            return buffer;
        }
    }
    std::string fileName;
    for(auto iter : mFileInfo){
        if(mFileSize - iter.second >= size){
            fileName = iter.first;
        }
    }
    if(fileName.length() == 0){
        //need open new file
        fileName = mOrigin->onAlloc(mFileSize);
        if (fileName.empty()) {
            MNN_ERROR("OpenCL mmap file alloc failed\n");
            return nullptr;
        }
        mFileInfo.insert(std::make_pair(fileName, 0));
    }

    std::shared_ptr<OpenCLMmapBufferNode> node(new OpenCLMmapBufferNode);
    cl_int ret = CL_SUCCESS;
    mTotalSize += size;
    node->fileName = fileName;
    node->size = size;
    node->offset = mFileInfo[fileName];
    mFileInfo[fileName] += size;
    char* srcPtr = (mUseCachedMmap > 1) ? mOrigin->dataPtr(fileName, node->offset, size) : nullptr;
    if (srcPtr != nullptr) {
        node->buffer.reset(new cl::Buffer(mContext, mFlag | CL_MEM_COPY_HOST_PTR, size, srcPtr, &ret));
        if (nullptr != node->buffer.get() && ret == CL_SUCCESS) {
            mOrigin->dropPages(fileName, node->offset, size);
            mAllBuffer.insert(std::make_pair(node->buffer.get(), node));
            return node->buffer;
        }
    }
    node->buffer.reset(new cl::Buffer(mContext, mFlag, size, NULL, &ret));
    if (nullptr == node->buffer.get() || ret != CL_SUCCESS) {
        MNN_ERROR("Alloc Buffer %lu error, code:%d \n", size, ret);
        return nullptr;
    }
    if(mUseCachedMmap > 1){
        auto CLptr = mCommand.enqueueMapBuffer(*node->buffer.get(), CL_TRUE, CL_MAP_WRITE, 0, node->size);
        if(CLptr == nullptr){
            MNN_ERROR("map buffer %d error\n", node->size);
            return nullptr;
        }
        mOrigin->read(fileName, node->offset, node->size, CLptr);
        mCommand.enqueueUnmapMemObject(*node->buffer.get(), CLptr);
    }
    mAllBuffer.insert(std::make_pair(node->buffer.get(), node));
    return node->buffer;
}

std::shared_ptr<cl::Image> MmapPool::allocImage(size_t w, size_t h, cl_channel_type type, bool separate) {
    if (!separate) {
        int minWaste  = 0;
        auto findIter = mFreeImageList.end();
        for (auto iterP = mFreeImageList.begin(); iterP != mFreeImageList.end(); iterP++) {
            auto& iter = *iterP;
            if (iter->w >= w && iter->h >= h && iter->type == type) {
                int waste = iter->w * iter->h - w * h;
                if (minWaste == 0 || waste < minWaste) {
                    findIter = iterP;
                    minWaste = waste;
                }
            }
        }
        if (findIter != mFreeImageList.end()) {
            auto image = (*findIter)->image;
            mFreeImageList.erase(findIter);
            return image;
        }
    }
    
    std::shared_ptr<OpenCLMmapImageNode> node(new OpenCLMmapImageNode);
    cl_int ret = CL_SUCCESS;
    size_t row_pitch, slice_pitch;
    node->w = w;
    node->h = h;
    node->type = type;
    node->image.reset(new cl::Image2D(mContext, mFlag, cl::ImageFormat(CL_RGBA, type), w, h, 0, nullptr, &ret));
    if (nullptr == node->image.get() || ret != CL_SUCCESS) {
        MNN_ERROR("Alloc Image %d x %d error, code:%d \n", w, h, ret);
        return nullptr;
    }
    auto CLptr = mCommand.enqueueMapImage(*node->image.get(), CL_TRUE, CL_MAP_WRITE, {0, 0, 0}, {w, h, 1}, &row_pitch, &slice_pitch);
    if(CLptr == nullptr){
        MNN_ERROR("map Image %d x %d error\n", w, h);
        return nullptr;
    }
    size_t size = h * row_pitch;
    
    std::string fileName;
    for(auto iter : mFileInfo){
        if(mFileSize - iter.second >= size){
            fileName = iter.first;
        }
    }
    if(fileName.length() == 0){
        //need open new file
        fileName = mOrigin->onAlloc(mFileSize);
        if (fileName.empty()) {
            MNN_ERROR("OpenCL mmap file alloc failed for image\n");
            return nullptr;
        }
        mFileInfo.insert(std::make_pair(fileName, 0));
    }
    node->fileName = fileName;
    node->size = size;
    node->offset = mFileInfo[fileName];
    mFileInfo[fileName] += size;
    if(mUseCachedMmap > 1){
        mOrigin->read(fileName, node->offset, node->size, CLptr);
    }
    
    mCommand.enqueueUnmapMemObject(*node->image.get(), CLptr);
    mAllImage.insert(std::make_pair(node->image.get(), node));
    return node->image;
}

void MmapPool::recycle(cl::Buffer* buffer, bool release) {
    auto iter = mAllBuffer.find(buffer);
    if (iter == mAllBuffer.end()) {
        MNN_ERROR("Error for recycle buffer\n");
        return;
    }
    if (release) {
        mAllBuffer.erase(iter);
        return;
    }
    mFreeBufferList.insert(std::make_pair(iter->second->size, iter->second));
}

void MmapPool::recycle(cl::Image* image, bool release) {
    auto iter = mAllImage.find(image);
    if (iter == mAllImage.end()) {
        MNN_ERROR("Error for recycle image\n");
        return;
    }
    if (release) {
        mAllImage.erase(iter);
        return;
    }
    mFreeImageList.push_back(iter->second);
}

void MmapPool::clear() {
    mFreeBufferList.clear();
    mFreeImageList.clear();
    mAllBuffer.clear();
    mAllImage.clear();
    mTotalSize = 0;
}

void MmapPool::releaseFreeList() {
    for(auto mf : mFreeBufferList){
        auto iter = mAllBuffer.find(mf.second->buffer.get());
        if (iter != mAllBuffer.end()) {
            mAllBuffer.erase(iter);
        }
    }
    mFreeBufferList.clear();
    
    for(auto mf : mFreeImageList){
        auto iter = mAllImage.find(mf->image.get());
        if (iter != mAllImage.end()) {
            mAllImage.erase(iter);
        }
    }
    mFreeImageList.clear();
}

void MmapPool::sync() {
    if (mHasSync) {
        return;
    }
    // A cache miss also needs a marker when every data file already exists.
    bool writeMarker = mUseCachedMmap == 1;
    if (writeMarker) {
        for (const auto& iter : mAllBuffer) {
            auto node = iter.second;
            auto CLptr = mCommand.enqueueMapBuffer(*node->buffer.get(), CL_TRUE, CL_MAP_READ, 0, node->size);
            if (CLptr == nullptr) {
                writeMarker = false;
                MNN_ERROR("map buffer %zu error\n", node->size);
                continue;
            }
            mOrigin->write(node->fileName, node->offset, node->size, CLptr);
            if (mCommand.enqueueUnmapMemObject(*node->buffer, CLptr) != CL_SUCCESS) {
                writeMarker = false;
            }
        }
        for (const auto& iter : mAllImage) {
            auto node = iter.second;
            size_t row_pitch, slice_pitch;
            size_t w = node->w;
            size_t h = node->h;
            auto CLptr = mCommand.enqueueMapImage(*node->image.get(), CL_TRUE, CL_MAP_READ, {0, 0, 0}, {w, h, 1}, &row_pitch, &slice_pitch);
            if (CLptr == nullptr) {
                writeMarker = false;
                MNN_ERROR("Failed to map OpenCL weight image\n");
                continue;
            }
            if (row_pitch * h == node->size) {
                mOrigin->write(node->fileName, node->offset, node->size, CLptr);
            } else {
                writeMarker = false;
            }
            if (mCommand.enqueueUnmapMemObject(*node->image, CLptr) != CL_SUCCESS) {
                writeMarker = false;
            }
        }
    }
    mOrigin->sync(writeMarker);
    mHasSync = true;
}

} // namespace OpenCL
} // namespace MNN
