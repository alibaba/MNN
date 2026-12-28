#include "dsprpc_interface.h"

#include <MNN/MNNDefine.h>
#include <dlfcn.h>

#include <mutex>

namespace {

std::mutex& dsprpcMutex() {
    static std::mutex mutex;
    return mutex;
}

std::shared_ptr<DspRpcInterface>& activeDspRpcInterface() {
    static std::shared_ptr<DspRpcInterface> interface;
    return interface;
}

std::shared_ptr<DspRpcInterface> acquireDspRpcInterface() {
    std::lock_guard<std::mutex> lock(dsprpcMutex());
    return activeDspRpcInterface();
}

}  // namespace

DspRpcInterface::DspRpcInterface() {
    mLib = dlopen("libcdsprpc.so", RTLD_LAZY | RTLD_LOCAL);
    if (mLib == nullptr) {
        MNN_ERROR("unable to load libcdsprpc.so");
        return;
    }
    mRpcmemInit = reinterpret_cast<decltype(mRpcmemInit)>(dlsym(mLib, "rpcmem_init"));
    mRpcmemDeinit = reinterpret_cast<decltype(mRpcmemDeinit)>(dlsym(mLib, "rpcmem_deinit"));
    mRpcmemAlloc = reinterpret_cast<decltype(mRpcmemAlloc)>(dlsym(mLib, "rpcmem_alloc"));
    mRpcmemFree = reinterpret_cast<decltype(mRpcmemFree)>(dlsym(mLib, "rpcmem_free"));
    mRpcmemToFd = reinterpret_cast<decltype(mRpcmemToFd)>(dlsym(mLib, "rpcmem_to_fd"));
    mRpcmemCacheFlush = reinterpret_cast<decltype(mRpcmemCacheFlush)>(dlsym(mLib, "rpcmem_cache_flush"));
    mRpcmemCacheInvalidate = reinterpret_cast<decltype(mRpcmemCacheInvalidate)>(dlsym(mLib, "rpcmem_cache_invalidate"));
    mFastrpcMmap = reinterpret_cast<decltype(mFastrpcMmap)>(dlsym(mLib, "fastrpc_mmap"));
    mFastrpcMunmap = reinterpret_cast<decltype(mFastrpcMunmap)>(dlsym(mLib, "fastrpc_munmap"));
    mRemoteHandle64Open = reinterpret_cast<decltype(mRemoteHandle64Open)>(dlsym(mLib, "remote_handle64_open"));
    mRemoteHandle64Close = reinterpret_cast<decltype(mRemoteHandle64Close)>(dlsym(mLib, "remote_handle64_close"));
    mRemoteHandle64Invoke = reinterpret_cast<decltype(mRemoteHandle64Invoke)>(dlsym(mLib, "remote_handle64_invoke"));
    mRemoteHandle64Control = reinterpret_cast<decltype(mRemoteHandle64Control)>(dlsym(mLib, "remote_handle64_control"));
    mRemoteHandleControl = reinterpret_cast<decltype(mRemoteHandleControl)>(dlsym(mLib, "remote_handle_control"));
    mRemoteSessionControl = reinterpret_cast<decltype(mRemoteSessionControl)>(dlsym(mLib, "remote_session_control"));
}

DspRpcInterface::~DspRpcInterface() {
    if (mLib != nullptr) {
        MNN_PRINT("[MNN::Hexagon] dlclose libcdsprpc.so\n");
        dlclose(mLib);
        mLib = nullptr;
    }
}

bool DspRpcInterface::valid() const {
    return mLib != nullptr && mRpcmemAlloc != nullptr && mRpcmemFree != nullptr && mRpcmemToFd != nullptr &&
           mFastrpcMmap != nullptr && mFastrpcMunmap != nullptr && mRemoteHandle64Open != nullptr &&
           mRemoteHandle64Close != nullptr && mRemoteHandle64Invoke != nullptr;
}

void DspRpcInterface::rpcmemInit() const {
    if (mRpcmemInit != nullptr) {
        mRpcmemInit();
    }
}

void DspRpcInterface::rpcmemDeinit() const {
    if (mRpcmemDeinit != nullptr) {
        mRpcmemDeinit();
    }
}

void* DspRpcInterface::rpcmemAlloc(int heapId, uint32_t flags, int size) const {
    return mRpcmemAlloc != nullptr ? mRpcmemAlloc(heapId, flags, size) : nullptr;
}

void DspRpcInterface::rpcmemFree(void* p) const {
    if (mRpcmemFree != nullptr) {
        mRpcmemFree(p);
    }
}

int DspRpcInterface::rpcmemToFd(void* p) const { return mRpcmemToFd != nullptr ? mRpcmemToFd(p) : -1; }

int DspRpcInterface::rpcmemCacheFlush(void* po, int size) const {
    return mRpcmemCacheFlush != nullptr ? mRpcmemCacheFlush(po, size) : -1;
}

int DspRpcInterface::rpcmemCacheInvalidate(void* po, int size) const {
    return mRpcmemCacheInvalidate != nullptr ? mRpcmemCacheInvalidate(po, size) : -1;
}

int DspRpcInterface::fastrpcMmap(int domain, int fd, void* addr, int offset, size_t length,
                                 enum fastrpc_map_flags flags) const {
    return mFastrpcMmap != nullptr ? mFastrpcMmap(domain, fd, addr, offset, length, flags) : -1;
}

int DspRpcInterface::fastrpcMunmap(int domain, int fd, void* addr, size_t length) const {
    return mFastrpcMunmap != nullptr ? mFastrpcMunmap(domain, fd, addr, length) : -1;
}

int DspRpcInterface::remoteHandle64Open(const char* name, uint64_t* ph) const {
    return mRemoteHandle64Open != nullptr ? mRemoteHandle64Open(name, ph) : -1;
}

int DspRpcInterface::remoteHandle64Close(uint64_t h) const {
    return mRemoteHandle64Close != nullptr ? mRemoteHandle64Close(h) : -1;
}

int DspRpcInterface::remoteHandle64Invoke(uint64_t h, uint32_t scalars, void* pra) const {
    return mRemoteHandle64Invoke != nullptr ? mRemoteHandle64Invoke(h, scalars, pra) : -1;
}

int DspRpcInterface::remoteHandle64Control(uint64_t h, uint32_t req, void* data, uint32_t datalen) const {
    return mRemoteHandle64Control != nullptr ? mRemoteHandle64Control(h, req, data, datalen) : -1;
}

int DspRpcInterface::remoteHandleControl(uint32_t req, void* data, uint32_t datalen) const {
    return mRemoteHandleControl != nullptr ? mRemoteHandleControl(req, data, datalen) : -1;
}

int DspRpcInterface::remoteSessionControl(uint32_t req, void* data, uint32_t datalen) const {
    return mRemoteSessionControl != nullptr ? mRemoteSessionControl(req, data, datalen) : -1;
}

bool DspRpcInterface::hasRemoteSessionControl() const {
    return mRemoteSessionControl != nullptr;
}

bool DspRpcInterface::hasRemoteHandleControl() const {
    return mRemoteHandleControl != nullptr;
}

void dsprpc_interface_set_active(const std::shared_ptr<DspRpcInterface>& interface) {
    std::lock_guard<std::mutex> lock(dsprpcMutex());
    activeDspRpcInterface() = interface;
}

void dsprpc_interface_clear_active(const DspRpcInterface* interface) {
    std::lock_guard<std::mutex> lock(dsprpcMutex());
    auto& active = activeDspRpcInterface();
    if (active.get() == interface) {
        active.reset();
    }
}

extern "C" {

void rpcmem_init(void) {
    auto interface = acquireDspRpcInterface();
    if (interface) {
        interface->rpcmemInit();
    }
}

void rpcmem_deinit(void) {
    auto interface = acquireDspRpcInterface();
    if (interface) {
        interface->rpcmemDeinit();
    }
}

void* rpcmem_alloc(int heap_id, uint32_t flags, int size) {
    auto interface = acquireDspRpcInterface();
    return interface ? interface->rpcmemAlloc(heap_id, flags, size) : nullptr;
}

void rpcmem_free(void* p) {
    auto interface = acquireDspRpcInterface();
    if (interface) {
        interface->rpcmemFree(p);
    }
}

int rpcmem_to_fd(void* p) {
    auto interface = acquireDspRpcInterface();
    return interface ? interface->rpcmemToFd(p) : -1;
}

int rpcmem_cache_flush(void* po, int size) {
    auto interface = acquireDspRpcInterface();
    return interface ? interface->rpcmemCacheFlush(po, size) : -1;
}

int rpcmem_cache_invalidate(void* po, int size) {
    auto interface = acquireDspRpcInterface();
    return interface ? interface->rpcmemCacheInvalidate(po, size) : -1;
}

int fastrpc_mmap(int domain, int fd, void* addr, int offset, size_t length, enum fastrpc_map_flags flags) {
    auto interface = acquireDspRpcInterface();
    return interface ? interface->fastrpcMmap(domain, fd, addr, offset, length, flags) : -1;
}

int fastrpc_munmap(int domain, int fd, void* addr, size_t length) {
    auto interface = acquireDspRpcInterface();
    return interface ? interface->fastrpcMunmap(domain, fd, addr, length) : -1;
}

int mnn_fastrpc_handle64_open(const char* name, uint64_t* ph) {
    auto interface = acquireDspRpcInterface();
    return interface ? interface->remoteHandle64Open(name, ph) : -1;
}

int mnn_fastrpc_handle64_close(uint64_t h) {
    auto interface = acquireDspRpcInterface();
    return interface ? interface->remoteHandle64Close(h) : -1;
}

int mnn_fastrpc_handle64_invoke(uint64_t h, uint32_t scalars, void* pra) {
    auto interface = acquireDspRpcInterface();
    return interface ? interface->remoteHandle64Invoke(h, scalars, pra) : -1;
}

int mnn_fastrpc_handle64_control(uint64_t h, uint32_t req, void* data, uint32_t datalen) {
    auto interface = acquireDspRpcInterface();
    return interface ? interface->remoteHandle64Control(h, req, data, datalen) : -1;
}

int mnn_fastrpc_handle_control(uint32_t req, void* data, uint32_t datalen) {
    auto interface = acquireDspRpcInterface();
    return interface ? interface->remoteHandleControl(req, data, datalen) : -1;
}

int mnn_fastrpc_session_control(uint32_t req, void* data, uint32_t datalen) {
    auto interface = acquireDspRpcInterface();
    return interface ? interface->remoteSessionControl(req, data, datalen) : -1;
}

int mnn_fastrpc_has_session_control(void) {
    auto interface = acquireDspRpcInterface();
    return (interface && interface->hasRemoteSessionControl()) ? 1 : 0;
}

int mnn_fastrpc_has_handle_control(void) {
    auto interface = acquireDspRpcInterface();
    return (interface && interface->hasRemoteHandleControl()) ? 1 : 0;
}

}  // extern "C"
