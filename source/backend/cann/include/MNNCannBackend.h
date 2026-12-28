// Optional CANN (Huawei Kirin NPU AscendC VM) backend plugin API. Core MNN ABI is unchanged.
#ifndef MNN_CANN_BACKEND_API_H
#define MNN_CANN_BACKEND_API_H

#include <MNN/MNNDefine.h>
#include <MNN/MNNForwardType.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MNN_CANN_CONFIG_VERSION 1u
#define MNN_CANN_PLUGIN_ABI_VERSION 1u

typedef enum {
    MNN_CANN_STATUS_SUCCESS = 0,
    MNN_CANN_STATUS_INVALID_ARGUMENT = 1,
    MNN_CANN_STATUS_NOT_COMPILED = 2,
    MNN_CANN_STATUS_UNAVAILABLE = 3,
    MNN_CANN_STATUS_MODE_CONFLICT = 4,
    MNN_CANN_STATUS_UNSUPPORTED_OPTION = 6,
} MNNCannStatus;

typedef enum {
    MNN_CANN_STAGE_CONFIG = 0,
    MNN_CANN_STAGE_RUNTIME = 1,
    MNN_CANN_STAGE_RESIZE = 2,
    MNN_CANN_STAGE_EXECUTE = 3,
    MNN_CANN_STAGE_COPY = 4,
} MNNCannStage;

/** Caller-owned synchronous diagnostics. Do not share between concurrent sessions. */
typedef struct {
    uint32_t structSize;
    uint32_t version;
    int32_t code;
    MNNCannStage stage;
    int64_t nativeCode;
    uint32_t readyCount;
    char message[512];
} MNNCannDiagnosticsV1;

/**
 * Pass through BackendConfig::sharedContext. The CANN Runtime copies all
 * strings and scalar options. diagnostics is borrowed and must outlive every
 * Session and Runtime clone that uses this configuration.
 *
 * - acceleratorResourceDirectory: Directory containing on-demand per-SoC VM .omc
 *   package files (cann_prefill_vm.omc, cann_decode_vm.omc, cann_moe_vm.omc).
 *   Required when built with MNN_CANN_EMBED_OMC=OFF; takes priority over
 *   embedded bundles when MNN_CANN_EMBED_OMC=ON.
 * - runtimeLibraryDirectory: Optional directory for NNRt / HiAI HCL runtime .so;
 *   empty/NULL uses the device's built-in ROM driver search path.
 */
typedef struct {
    uint32_t structSize;
    uint32_t version;
    const char* runtimeLibraryDirectory;
    const char* acceleratorResourceDirectory;
    uint32_t maxKvSeqLen;
    MNNCannDiagnosticsV1* diagnostics;
} MNNCannBackendConfigV1;

typedef struct {
    uint32_t structSize;
    uint32_t abiVersion;
    MNNForwardType forwardType;
    MNNCannStatus (*registerRuntime)(void);
    MNNCannStatus (*validateModel)(const MNNCannBackendConfigV1*, const void*, size_t);
} MNNCannBackendApiV1;

typedef const MNNCannBackendApiV1* (*MNNGetCannBackendApiV1Fn)(void);

/** Register before concurrent MNN use and keep the plugin loaded afterwards. */
MNN_PUBLIC MNNCannStatus MNNRegisterCANNRuntime(void);
MNN_PUBLIC const MNNCannBackendApiV1* MNNGetCannBackendApiV1(void);

#ifdef __cplusplus
}
#endif
#endif
