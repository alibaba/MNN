#include "htp_ops_embedded_host.h"

#include "dsprpc_interface.h"
#include "host/skel_bundle.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__ANDROID__) && defined(MNN_USE_LOGCAT)
#include <android/log.h>
#define HTP_LOG(fmt, ...) __android_log_print(ANDROID_LOG_INFO, "MNNHexagon", fmt, ##__VA_ARGS__)
#else
#define HTP_LOG(fmt, ...) fprintf(stderr, fmt, ##__VA_ARGS__)
#endif

// Self-contained FastRPC host stub matching Qualcomm Hexagon SDK remote.h and
// QAIC-generated htp_ops_stub.c (for htp_ops.idl). Calls libcdsprpc.so symbols
// indirectly through DspRpcInterface so libMNN_Hexagon.so needs neither
// Hexagon SDK headers at compile time nor DT_NEEDED libcdsprpc.so at link time.

#define MNN_AEE_SUCCESS 0
#define MNN_AEE_EFAILED 1
#define MNN_AEE_ENOMEMORY 2
#define MNN_AEE_EBADPARM 6
#define MNN_AEE_EUNSUPPORTED 20
#define MNN_AEE_EUNSUPPORTEDAPI 0x10040014u

#define MNN_REMOTE_SCALARS_MAKE(nMethod, nIn, nOut) \
    ((((uint32_t)(nMethod) & 0x1fu) << 24) | (((uint32_t)(nIn) & 0xffu) << 16) | (((uint32_t)(nOut) & 0xffu) << 8))

// remote_handle_control / remote_handle64_control request IDs (remote.h).
#define MNN_DSPRPC_CONTROL_LATENCY 1u
#define MNN_DSPRPC_GET_DSP_INFO 2u

// remote_session_control request IDs (remote.h).
#define MNN_DSPRPC_CONTROL_UNSIGNED_MODULE 2u

// remote_dsp_attributes (remote.h).
#define MNN_DSP_ATTR_ARCH_VER 6u

// remote_rpc_latency_flags (remote.h).
#define MNN_RPC_PM_QOS 1u

typedef struct {
    void* pv;
    size_t nLen;
} MnnRemoteBuf;

typedef union {
    MnnRemoteBuf buf;
    uint32_t h;
    uint64_t h64;
    struct {
        int32_t fd;
        uint32_t offset;
    } dma;
} MnnRemoteArg;

typedef struct {
    uint32_t domain;
    uint32_t attribute_ID;
    uint32_t capability;
} MnnRemoteDspCapability;

typedef struct {
    int domain;
    int enable;
} MnnRemoteControlUnsignedModule;

typedef struct {
    uint32_t enable;
    uint32_t latency;
} MnnRemoteControlLatency;

static const uint64_t kInvalidSessionHandle = (uint64_t)-1;
static pthread_mutex_t gSessionMutex = PTHREAD_MUTEX_INITIALIZER;
static uint64_t gSessionHandle = (uint64_t)-1;
static int gSessionRefCount = 0;
static int gMemfdOpenFailed = 0;

static const char* kSkelFallback = "libMNN_htpops_skel.so";
static const char* kUriPrefix = "file:///";
static const char* kUriSuffix = "?htp_ops_skel_handle_invoke&_modver=1.0";

static const char* domain_uri_for_id(int domain_id) {
    switch (domain_id) {
        case ADSP_DOMAIN_ID:
            return "&_dom=adsp";
        case MDSP_DOMAIN_ID:
            return "&_dom=mdsp";
        case SDSP_DOMAIN_ID:
            return "&_dom=sdsp";
        case CDSP_DOMAIN_ID:
            return "&_dom=cdsp";
        case CDSP1_DOMAIN_ID:
            return "&_dom=cdsp1";
        default:
            return NULL;
    }
}

static int query_hex_arch_ver(int domain_id, uint32_t* capability) {
    *capability = 0;
    if (!mnn_fastrpc_has_handle_control()) {
        return (int)MNN_AEE_EUNSUPPORTEDAPI;
    }
    MnnRemoteDspCapability cap;
    cap.domain = (uint32_t)domain_id;
    cap.attribute_ID = MNN_DSP_ATTR_ARCH_VER;
    cap.capability = 0;
    int err = mnn_fastrpc_handle_control(MNN_DSPRPC_GET_DSP_INFO, &cap, (uint32_t)sizeof(cap));
    if (((unsigned int)err & 0xffu) == (MNN_AEE_EUNSUPPORTEDAPI & 0xffu)) {
        return MNN_AEE_SUCCESS;
    }
    if (err == MNN_AEE_SUCCESS) {
        *capability = cap.capability;
    }
    return err;
}

static const char* select_skel_name(int domain_id, char* buffer, size_t buffer_size, uint32_t* expected_arch) {
    uint32_t capability = 0;
    int err = query_hex_arch_ver(domain_id, &capability);
    uint32_t arch = capability & 0xffu;
    *expected_arch = 0;
    if (err != MNN_AEE_SUCCESS || arch == 0) {
        HTP_LOG("[MNN::Hexagon] get_hex_arch_ver failed, fallback to %s, err=0x%x capability=0x%x\n", kSkelFallback,
                err, capability);
        return kSkelFallback;
    }
    *expected_arch = arch;
    snprintf(buffer, buffer_size, "libMNN_htpops_skelV%02X.so", arch);
    HTP_LOG("[MNN::Hexagon] DSP arch capability=0x%x, use skel: %s\n", capability, buffer);
    return buffer;
}

static int invoke_no_args(uint64_t handle, uint32_t mid) {
    return mnn_fastrpc_handle64_invoke(handle, MNN_REMOTE_SCALARS_MAKE(mid, 0, 0), NULL);
}

static int invoke_out_u32(uint64_t handle, uint32_t mid, uint32_t* out0) {
    MnnRemoteArg pra[1];
    uint32_t prim_out[1] = {0};
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = prim_out;
    pra[0].buf.nLen = sizeof(prim_out);
    int err = mnn_fastrpc_handle64_invoke(handle, MNN_REMOTE_SCALARS_MAKE(mid, 0, 1), pra);
    if (err == MNN_AEE_SUCCESS && out0 != NULL) {
        *out0 = prim_out[0];
    }
    return err;
}

static int invoke_in_i32s(uint64_t handle, uint32_t mid, const int32_t* args, size_t count) {
    MnnRemoteArg pra[1];
    uint32_t prim_in[9];
    if (count > 9) {
        return MNN_AEE_EBADPARM;
    }
    for (size_t i = 0; i < count; ++i) {
        prim_in[i] = (uint32_t)args[i];
    }
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = prim_in;
    pra[0].buf.nLen = count * sizeof(uint32_t);
    return mnn_fastrpc_handle64_invoke(handle, MNN_REMOTE_SCALARS_MAKE(mid, 1, 0), pra);
}

static uint64_t load_session_handle(void) {
    return __atomic_load_n(&gSessionHandle, __ATOMIC_ACQUIRE);
}

static void store_session_handle(uint64_t handle) {
    __atomic_store_n(&gSessionHandle, handle, __ATOMIC_RELEASE);
}

static int handle_is_invalid(uint64_t handle) {
    return handle == 0 || handle == kInvalidSessionHandle;
}

static int verify_skel_arch(uint64_t handle, uint32_t expected_arch) {
    if (expected_arch == 0) {
        return 0;
    }
    uint32_t skel_arch = 0;
    int err = invoke_out_u32(handle, 3u, &skel_arch);
    if (err != MNN_AEE_SUCCESS) {
        HTP_LOG("[MNN::Hexagon] get_skel_arch failed: 0x%x\n", err);
        return -1;
    }
    if (skel_arch != expected_arch) {
        HTP_LOG("[MNN::Hexagon] skel arch mismatch, expected V%02X, got V%02X\n", expected_arch, skel_arch);
        return -1;
    }
    HTP_LOG("[MNN::Hexagon] skel arch verified: V%02X\n", skel_arch);
    return 0;
}

int mnn_htp_open_dsp_session(int domain_id, int unsigned_pd_enabled) {
    int err = MNN_AEE_SUCCESS;
    char* uri_domain = NULL;

    pthread_mutex_lock(&gSessionMutex);
    if (!handle_is_invalid(gSessionHandle)) {
        ++gSessionRefCount;
        pthread_mutex_unlock(&gSessionMutex);
        return 0;
    }

    const char* domain_uri = domain_uri_for_id(domain_id);
    if (domain_uri == NULL) {
        HTP_LOG("[MNN::Hexagon] invalid DSP domain id %d\n", domain_id);
        pthread_mutex_unlock(&gSessionMutex);
        return -1;
    }

    if (unsigned_pd_enabled) {
        if (mnn_fastrpc_has_session_control()) {
            MnnRemoteControlUnsignedModule ctrl;
            ctrl.domain = domain_id;
            ctrl.enable = 1;
            err = mnn_fastrpc_session_control(MNN_DSPRPC_CONTROL_UNSIGNED_MODULE, &ctrl, (uint32_t)sizeof(ctrl));
            if (err != MNN_AEE_SUCCESS) {
                HTP_LOG("[MNN::Hexagon] remote_session_control(unsigned) failed: 0x%x\n", err);
                goto bail;
            }
        } else {
            HTP_LOG("[MNN::Hexagon] remote_session_control is not supported on this device\n");
            err = MNN_AEE_EUNSUPPORTED;
            goto bail;
        }
    }

    char skel_name_buffer[64];
    uint32_t expected_skel_arch = 0;
    const char* skel_name =
        select_skel_name(domain_id, skel_name_buffer, sizeof(skel_name_buffer), &expected_skel_arch);

    if (expected_skel_arch == 0) {
        HTP_LOG("[MNN::Hexagon] unable to determine DSP arch; falling back to backup backend\n");
        err = MNN_AEE_EUNSUPPORTED;
        goto bail;
    }

    int opened = 0;
    uint64_t opened_handle = kInvalidSessionHandle;
    if (!gMemfdOpenFailed) {
        int memfd = htp_skel_bundle_prepare_memfd(expected_skel_arch);
        if (memfd >= 0) {
            char mem_uri[128];
            int mn = snprintf(mem_uri, sizeof(mem_uri), "%s%d%s%s", kUriPrefix, memfd, kUriSuffix, domain_uri);
            if (mn > 0 && (size_t)mn < sizeof(mem_uri)) {
                err = mnn_fastrpc_handle64_open(mem_uri, &opened_handle);
                close(memfd);
                if (err == MNN_AEE_SUCCESS && verify_skel_arch(opened_handle, expected_skel_arch) != 0) {
                    mnn_fastrpc_handle64_close(opened_handle);
                    opened_handle = kInvalidSessionHandle;
                    err = MNN_AEE_EFAILED;
                }
                if (err == MNN_AEE_SUCCESS) {
                    opened = 1;
                } else {
                    gMemfdOpenFailed = 1;
                    HTP_LOG("[MNN::Hexagon] memfd skel open failed (0x%08x), falling back to disk cache\n",
                            (unsigned int)err);
                    opened_handle = kInvalidSessionHandle;
                }
            } else {
                close(memfd);
            }
        }
    }

    if (!opened) {
        int bundle_status = htp_skel_bundle_prepare(expected_skel_arch, skel_name);
        if (bundle_status <= 0) {
            HTP_LOG("[MNN::Hexagon] embedded skel bundle unavailable for %s (V%02X); falling back to backup backend\n",
                    skel_name, expected_skel_arch);
            err = MNN_AEE_EUNSUPPORTED;
            goto bail;
        }

        const size_t uri_len = strlen(kUriPrefix) + strlen(skel_name) + strlen(kUriSuffix) + strlen(domain_uri) + 1;
        uri_domain = (char*)malloc(uri_len);
        if (uri_domain == NULL) {
            err = MNN_AEE_ENOMEMORY;
            goto bail;
        }
        int n = snprintf(uri_domain, uri_len, "%s%s%s%s", kUriPrefix, skel_name, kUriSuffix, domain_uri);
        if (n < 0 || (size_t)n >= uri_len) {
            err = MNN_AEE_EFAILED;
            goto bail;
        }

        err = mnn_fastrpc_handle64_open(uri_domain, &opened_handle);
        if (err == MNN_AEE_SUCCESS && verify_skel_arch(opened_handle, expected_skel_arch) != 0) {
            mnn_fastrpc_handle64_close(opened_handle);
            opened_handle = kInvalidSessionHandle;
            err = MNN_AEE_EFAILED;
        }
        if (err != MNN_AEE_SUCCESS && bundle_status == 1) {
            // Cached skel may have been corrupted on disk (e.g. crash/power-loss).
            // Force one clean re-extraction from the CRC32-verified bundle and retry.
            HTP_LOG("[MNN::Hexagon] open failed after cache hit (0x%08x), re-extracting %s\n", (unsigned int)err,
                    skel_name);
            if (htp_skel_bundle_prepare_ex(expected_skel_arch, skel_name, 1) > 0) {
                err = mnn_fastrpc_handle64_open(uri_domain, &opened_handle);
                if (err == MNN_AEE_SUCCESS && verify_skel_arch(opened_handle, expected_skel_arch) != 0) {
                    mnn_fastrpc_handle64_close(opened_handle);
                    opened_handle = kInvalidSessionHandle;
                    err = MNN_AEE_EFAILED;
                }
            }
        }
        if (err != MNN_AEE_SUCCESS) {
            HTP_LOG("[MNN::Hexagon] DSP session open failed: 0x%08x\n", (unsigned int)err);
            opened_handle = kInvalidSessionHandle;
            goto bail;
        }
    }

    MnnRemoteControlLatency lat_ctrl;
    lat_ctrl.enable = MNN_RPC_PM_QOS;
    lat_ctrl.latency = 50;
    err =
        mnn_fastrpc_handle64_control(opened_handle, MNN_DSPRPC_CONTROL_LATENCY, &lat_ctrl, (uint32_t)sizeof(lat_ctrl));
    if (err != MNN_AEE_SUCCESS) {
        HTP_LOG("[MNN::Hexagon] enabling FastRPC QoS failed: 0x%08x\n", (unsigned int)err);
        mnn_fastrpc_handle64_close(opened_handle);
        opened_handle = kInvalidSessionHandle;
        goto bail;
    }
    store_session_handle(opened_handle);
    gSessionRefCount = 1;

bail:
    free(uri_domain);
    pthread_mutex_unlock(&gSessionMutex);
    return err == MNN_AEE_SUCCESS ? 0 : -1;
}

void mnn_htp_close_dsp_session(void) {
    pthread_mutex_lock(&gSessionMutex);
    uint64_t handle = load_session_handle();
    if (handle_is_invalid(handle)) {
        gSessionRefCount = 0;
        pthread_mutex_unlock(&gSessionMutex);
        return;
    }
    if (gSessionRefCount > 1) {
        --gSessionRefCount;
        pthread_mutex_unlock(&gSessionMutex);
        return;
    }
    store_session_handle(kInvalidSessionHandle);
    gSessionRefCount = 0;
    mnn_fastrpc_handle64_close(handle);
    pthread_mutex_unlock(&gSessionMutex);
}

int mnn_htp_init_backend(void) {
    const uint64_t handle = load_session_handle();
    if (handle_is_invalid(handle)) {
        return -1;
    }
    return invoke_no_args(handle, 2u) == MNN_AEE_SUCCESS ? 0 : -1;
}

int mnn_htp_rpc_power_acquire(void) {
    const uint64_t handle = load_session_handle();
    if (handle_is_invalid(handle)) {
        return -1;
    }
    return invoke_no_args(handle, 4u);
}

int mnn_htp_rpc_power_release(void) {
    const uint64_t handle = load_session_handle();
    if (handle_is_invalid(handle)) {
        return -1;
    }
    return invoke_no_args(handle, 5u);
}

int mnn_htp_rpc_getInfo(int fd, int offset) {
    const uint64_t handle = load_session_handle();
    if (handle_is_invalid(handle)) {
        return -1;
    }
    const int32_t args[2] = {fd, offset};
    return invoke_in_i32s(handle, 6u, args, 2);
}

int mnn_htp_rpc_getInfoProfile(int fd, int offset) {
    const uint64_t handle = load_session_handle();
    if (handle_is_invalid(handle)) {
        return -1;
    }
    const int32_t args[2] = {fd, offset};
    return invoke_in_i32s(handle, 7u, args, 2);
}

int mnn_htp_rpc_execute_command_group(int groupFd, int groupOffset, int count, int syncGroupFd, int syncGroupOffset,
                                      int syncGroupSize) {
    const uint64_t handle = load_session_handle();
    if (handle_is_invalid(handle)) {
        return -1;
    }
    const int32_t args[6] = {groupFd, groupOffset, count, syncGroupFd, syncGroupOffset, syncGroupSize};
    return invoke_in_i32s(handle, 8u, args, 6);
}

int mnn_htp_rpc_execute_command_group_profile(int groupFd, int groupOffset, int count, int syncGroupFd,
                                              int syncGroupOffset, int syncGroupSize, int profileFd, int profileOffset,
                                              int profileSize) {
    const uint64_t handle = load_session_handle();
    if (handle_is_invalid(handle)) {
        return -1;
    }
    const int32_t args[9] = {groupFd,       groupOffset, count,         syncGroupFd, syncGroupOffset,
                             syncGroupSize, profileFd,   profileOffset, profileSize};
    return invoke_in_i32s(handle, 9u, args, 9);
}
