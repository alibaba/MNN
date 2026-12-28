#pragma once

#include <stdint.h>
#include <stdlib.h>

#ifdef __cplusplus
#include <memory>
#endif

#ifdef __cplusplus
extern "C" {
#endif

// see hexagon SDK remote.h
/** Defines the domain IDs for supported DSPs */
#define ADSP_DOMAIN_ID    0
#define MDSP_DOMAIN_ID    1
#define SDSP_DOMAIN_ID    2
#define CDSP_DOMAIN_ID    3
#define CDSP1_DOMAIN_ID   4

// rpcmem
void   rpcmem_init(void);
void   rpcmem_deinit(void);
void * rpcmem_alloc(int heap_id, uint32_t flags, int size);
void   rpcmem_free(void * p);
int    rpcmem_to_fd(void * p);
int    rpcmem_cache_flush(void * po, int size);
int    rpcmem_cache_invalidate(void * po, int size);

#define RPCMEM_FLAG_UNCACHED 0
#define RPCMEM_FLAG_CACHED   1  // Allocate memory with the same properties as the ION_FLAG_CACHED flag

enum rpc_heap_ids {
    RPCMEM_HEAP_ID_SECURE = 9,
    RPCMEM_HEAP_ID_CONTIG = 22,
    RPCMEM_HEAP_ID_SYSTEM = 25,
};

// fastrpc mmap & munmap
/**
 * @enum fastrpc_map_flags for fastrpc_mmap and fastrpc_munmap
 * @brief Types of maps with cache maintenance
 */
enum fastrpc_map_flags {
    /**
     * Map memory pages with RW- permission and CACHE WRITEBACK.
     * Driver will clean cache when buffer passed in a FastRPC call.
     * Same remote virtual address will be assigned for subsequent
     * FastRPC calls.
     */
    FASTRPC_MAP_STATIC,

    /** Reserved for compatibility with deprecated flag */
    FASTRPC_MAP_RESERVED,

    /**
     * Map memory pages with RW- permission and CACHE WRITEBACK.
     * Mapping tagged with a file descriptor. User is responsible for
     * maintenance of CPU and DSP caches for the buffer. Get virtual address
     * of buffer on DSP using HAP_mmap_get() and HAP_mmap_put() functions.
     */
    FASTRPC_MAP_FD,

    /**
     * Mapping delayed until user calls HAP_mmap() and HAP_munmap()
     * functions on DSP. User is responsible for maintenance of CPU and DSP
     * caches for the buffer. Delayed mapping is useful for users to map
     * buffer on DSP with other than default permissions and cache modes
     * using HAP_mmap() and HAP_munmap() functions.
     */
    FASTRPC_MAP_FD_DELAYED,

    /** Reserved for compatibility **/
    FASTRPC_MAP_RESERVED_4,
    FASTRPC_MAP_RESERVED_5,
    FASTRPC_MAP_RESERVED_6,
    FASTRPC_MAP_RESERVED_7,
    FASTRPC_MAP_RESERVED_8,
    FASTRPC_MAP_RESERVED_9,
    FASTRPC_MAP_RESERVED_10,
    FASTRPC_MAP_RESERVED_11,
    FASTRPC_MAP_RESERVED_12,
    FASTRPC_MAP_RESERVED_13,
    FASTRPC_MAP_RESERVED_14,
    FASTRPC_MAP_RESERVED_15,

    /**
     * This flag is used to skip CPU mapping,
     * otherwise behaves similar to FASTRPC_MAP_FD_DELAYED flag.
     */
    FASTRPC_MAP_FD_NOMAP,

    /** Update FASTRPC_MAP_MAX when adding new value to this enum **/
};

int fastrpc_mmap(int domain, int fd, void * addr, int offset, size_t length, enum fastrpc_map_flags flags);
int fastrpc_munmap(int domain, int fd, void * addr, size_t length);

// FastRPC host session & invoke shims routed through dynamically-loaded libcdsprpc.so.
int mnn_fastrpc_handle64_open(const char* name, uint64_t* ph);
int mnn_fastrpc_handle64_close(uint64_t h);
int mnn_fastrpc_handle64_invoke(uint64_t h, uint32_t scalars, void* pra);
int mnn_fastrpc_handle64_control(uint64_t h, uint32_t req, void* data, uint32_t datalen);
int mnn_fastrpc_handle_control(uint32_t req, void* data, uint32_t datalen);
int mnn_fastrpc_session_control(uint32_t req, void* data, uint32_t datalen);
int mnn_fastrpc_has_session_control(void);
int mnn_fastrpc_has_handle_control(void);

#ifdef __cplusplus
}

class DspRpcInterface {
public:
    DspRpcInterface();
    ~DspRpcInterface();
    bool valid() const;

    void rpcmemInit() const;
    void rpcmemDeinit() const;
    void* rpcmemAlloc(int heapId, uint32_t flags, int size) const;
    void rpcmemFree(void* p) const;
    int rpcmemToFd(void* p) const;
    int rpcmemCacheFlush(void* po, int size) const;
    int rpcmemCacheInvalidate(void* po, int size) const;
    int fastrpcMmap(int domain, int fd, void* addr, int offset, size_t length, enum fastrpc_map_flags flags) const;
    int fastrpcMunmap(int domain, int fd, void* addr, size_t length) const;
    int remoteHandle64Open(const char* name, uint64_t* ph) const;
    int remoteHandle64Close(uint64_t h) const;
    int remoteHandle64Invoke(uint64_t h, uint32_t scalars, void* pra) const;
    int remoteHandle64Control(uint64_t h, uint32_t req, void* data, uint32_t datalen) const;
    int remoteHandleControl(uint32_t req, void* data, uint32_t datalen) const;
    int remoteSessionControl(uint32_t req, void* data, uint32_t datalen) const;
    bool hasRemoteSessionControl() const;
    bool hasRemoteHandleControl() const;

private:
    void* mLib = nullptr;
    void (*mRpcmemInit)() = nullptr;
    void (*mRpcmemDeinit)() = nullptr;
    void* (*mRpcmemAlloc)(int heapId, uint32_t flags, int size) = nullptr;
    void (*mRpcmemFree)(void* p) = nullptr;
    int (*mRpcmemToFd)(void* p) = nullptr;
    int (*mRpcmemCacheFlush)(void* po, int size) = nullptr;
    int (*mRpcmemCacheInvalidate)(void* po, int size) = nullptr;

    int (*mFastrpcMmap)(int domain, int fd, void* addr, int offset, size_t length,
                        enum fastrpc_map_flags flags) = nullptr;
    int (*mFastrpcMunmap)(int domain, int fd, void* addr, size_t length) = nullptr;
    int (*mRemoteHandle64Open)(const char* name, uint64_t* ph) = nullptr;
    int (*mRemoteHandle64Close)(uint64_t h) = nullptr;
    int (*mRemoteHandle64Invoke)(uint64_t h, uint32_t scalars, void* pra) = nullptr;
    int (*mRemoteHandle64Control)(uint64_t h, uint32_t req, void* data, uint32_t datalen) = nullptr;
    int (*mRemoteHandleControl)(uint32_t req, void* data, uint32_t datalen) = nullptr;
    int (*mRemoteSessionControl)(uint32_t req, void* data, uint32_t datalen) = nullptr;
};

void dsprpc_interface_set_active(const std::shared_ptr<DspRpcInterface>& interface);
void dsprpc_interface_clear_active(const DspRpcInterface* interface);
#endif
