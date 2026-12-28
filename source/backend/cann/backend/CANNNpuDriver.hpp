#ifndef MNN_CANN_NPU_DRIVER_HPP
#define MNN_CANN_NPU_DRIVER_HPP

#include <cstddef>
#include <cstdint>

// Use OpenHarmony's official NNRt header when building against the OHOS sysroot;
// fall back to ABI-compatible opaque C declarations when building standalone
// plugins (e.g. Android NDK libMNN_CANN.so) where all symbols are resolved via dlopen.
#if defined(__has_include)
#if __has_include("neural_network_runtime/neural_network_core.h")
#define MNN_CANN_HAS_SYSTEM_NNRT_HEADER 1
#endif
#endif

#ifdef MNN_CANN_HAS_SYSTEM_NNRT_HEADER
#include "neural_network_runtime/neural_network_core.h"
#else
extern "C" {

typedef struct OH_NNModel OH_NNModel;
typedef struct OH_NNCompilation OH_NNCompilation;
typedef struct OH_NNExecutor OH_NNExecutor;
typedef struct NN_QuantParam NN_QuantParam;
typedef struct NN_TensorDesc NN_TensorDesc;
typedef struct NN_Tensor NN_Tensor;

typedef enum {
    OH_NN_PERFORMANCE_NONE = 0,
    OH_NN_PERFORMANCE_LOW = 1,
    OH_NN_PERFORMANCE_MEDIUM = 2,
    OH_NN_PERFORMANCE_HIGH = 3,
    OH_NN_PERFORMANCE_EXTREME = 4
} OH_NN_PerformanceMode;

typedef enum {
    OH_NN_PRIORITY_NONE = 0,
    OH_NN_PRIORITY_LOW = 1,
    OH_NN_PRIORITY_MEDIUM = 2,
    OH_NN_PRIORITY_HIGH = 3
} OH_NN_Priority;

typedef enum {
    OH_NN_SUCCESS = 0,
    OH_NN_FAILED = 1,
    OH_NN_INVALID_PARAMETER = 2,
    OH_NN_MEMORY_ERROR = 3,
    OH_NN_OPERATION_FORBIDDEN = 4,
    OH_NN_NULL_PTR = 5,
    OH_NN_INVALID_FILE = 6,
    OH_NN_UNAVALIDABLE_DEVICE = 7,
    OH_NN_INVALID_PATH = 8,
    OH_NN_TIMEOUT = 9,
    OH_NN_UNSUPPORTED = 10,
    OH_NN_CONNECTION_EXCEPTION = 11,
    OH_NN_SAVE_CACHE_EXCEPTION = 12,
    OH_NN_DYNAMIC_SHAPE = 13,
    OH_NN_UNAVAILABLE_DEVICE = 14
} OH_NN_ReturnCode;

} // extern "C"
#endif

#include <string>
#include <vector>

namespace MNN {
namespace CANN {

struct CannOmcBlobView;

bool fileExistsNonEmpty(const std::string& path);
bool resolveOmcBlobBytes(const CannOmcBlobView& blob, std::vector<uint8_t>& scratch, const uint8_t*& outData,
                         size_t& outSize);
std::string detectDeviceSocHint(const std::string& runtimeDevName);
std::vector<size_t> buildSocCandidateOrder(const std::string& lowerHint, int cachedIdx);

// Dual-OS dynamic driver: HarmonyOS NEXT NNRt (libneural_network_core.so) + Android/HMOS4 HiAI HCL
struct NNRtVmApi {
    enum class DriverKind : uint8_t {
        None = 0,
        OhosNnrt = 1,
        HiaiHcl = 2,
    };

    using GetAllDevicesIDFn = OH_NN_ReturnCode (*)(const size_t**, uint32_t*);
    using GetDeviceNameFn = OH_NN_ReturnCode (*)(size_t, const char**);
    using ConstructWithBufferFn = OH_NNCompilation* (*)(const void*, size_t);
    using ConstructWithFileFn = OH_NNCompilation* (*)(const char*);
    using CompilationSetDeviceFn = OH_NN_ReturnCode (*)(OH_NNCompilation*, size_t);
    using CompilationSetPerfModeFn = OH_NN_ReturnCode (*)(OH_NNCompilation*, OH_NN_PerformanceMode);
    using CompilationSetPriorityFn = OH_NN_ReturnCode (*)(OH_NNCompilation*, OH_NN_Priority);
    using CompilationBuildFn = OH_NN_ReturnCode (*)(OH_NNCompilation*);
    using CompilationDestroyFn = void (*)(OH_NNCompilation**);
    using ExecutorConstructFn = OH_NNExecutor* (*)(OH_NNCompilation*);
    using ExecutorDestroyFn = void (*)(OH_NNExecutor**);
    using ExecutorGetCountFn = OH_NN_ReturnCode (*)(const OH_NNExecutor*, size_t*);
    using ExecutorCreateInputDescFn = NN_TensorDesc* (*)(const OH_NNExecutor*, size_t);
    using ExecutorCreateOutputDescFn = NN_TensorDesc* (*)(const OH_NNExecutor*, size_t);
    using ExecutorRunSyncFn = OH_NN_ReturnCode (*)(OH_NNExecutor*, NN_Tensor*[], size_t, NN_Tensor*[], size_t);
    using TensorDescGetByteSizeFn = OH_NN_ReturnCode (*)(const NN_TensorDesc*, size_t*);
    using TensorDescDestroyFn = OH_NN_ReturnCode (*)(NN_TensorDesc**);
    using TensorCreateFn = NN_Tensor* (*)(size_t, NN_TensorDesc*);
    using TensorDestroyFn = OH_NN_ReturnCode (*)(NN_Tensor**);
    using TensorGetDataBufferFn = void* (*)(const NN_Tensor*);
    using HiAISetBandModeFn = OH_NN_ReturnCode (*)(OH_NNCompilation*, int32_t);
    using HiAICheckCompatBufFn = int32_t (*)(const void*, size_t);

    using HclFoundationGetSymFn = void* (*)(const char*);
    using HclIsNpuSupportFn = int32_t (*)();
    using HclGetVersionFn = const char* (*)();
    using HclRestoreBufFn = void* (*)(const void*, size_t);
    using HclRestoreFileFn = void* (*)(const char*);
    using HclBuiltDestroyFn = void (*)(void**);
    using HclBuiltCheckCompatFn = int32_t (*)(const void*, int32_t*);
    using HclBuiltGetTensorNumFn = int32_t (*)(const void*);
    using HclBuiltGetDescFn = void* (*)(const void*, size_t);
    using HclInitOptsCreateFn = void* (*)();
    using HclInitOptsDestroyFn = void (*)(void**);
    using HclInitOptsSetIntFn = void (*)(void*, int32_t);
    using HclMgrCreateFn = void* (*)();
    using HclMgrDestroyFn = void (*)(void**);
    using HclMgrInitFn = int32_t (*)(void*, const void*, const void*, const void*);
    using HclMgrSetPrioFn = int32_t (*)(void*, int32_t);
    using HclMgrDeinitFn = int32_t (*)(void*);
    using HclMgrRunFn = int32_t (*)(void*, void*[], int32_t, void*[], int32_t);
    using HclBufCreateFn = void* (*)(const void*);
    using HclBufDestroyFn = void (*)(void**);
    using HclBufGetDataFn = void* (*)(const void*);
    using HclDescGetByteSizeFn = size_t (*)(const void*);
    using HclDescDestroyFn = void (*)(void**);

    struct HclCompWrap {
        void* builtModel = nullptr;
        std::vector<uint8_t> modelBuf;
        int32_t perfMode = 4;
        int32_t bandMode = 0;
        int32_t priority = 5;
    };

    struct HclExecWrap {
        void* builtModel = nullptr;
        void* manager = nullptr;
        bool inited = false;
    };

    DriverKind kind = DriverKind::None;
    void* coreHandle = nullptr;
    void* hiaiHandle = nullptr;
    void* hiaiEnhanceHandle = nullptr;
    void* hclHandle = nullptr;
    void* hclTensorHandle = nullptr;
    bool ownsHclHandle = false;
    bool ownsHclTensorHandle = false;
    size_t hclSyntheticDevId = 1;
    std::string hclDevName = "HIAI_HCL_NPU";

    GetAllDevicesIDFn fnGetAllDevicesID = nullptr;
    GetDeviceNameFn fnGetDeviceName = nullptr;
    ConstructWithBufferFn fnConstructWithBuffer = nullptr;
    ConstructWithFileFn fnConstructWithFile = nullptr;
    CompilationSetDeviceFn fnCompilationSetDevice = nullptr;
    CompilationSetPerfModeFn fnCompilationSetPerfMode = nullptr;
    CompilationSetPriorityFn fnCompilationSetPriority = nullptr;
    CompilationBuildFn fnCompilationBuild = nullptr;
    CompilationDestroyFn fnCompilationDestroy = nullptr;
    ExecutorConstructFn fnExecutorConstruct = nullptr;
    ExecutorDestroyFn fnExecutorDestroy = nullptr;
    ExecutorGetCountFn fnExecutorGetInputCount = nullptr;
    ExecutorGetCountFn fnExecutorGetOutputCount = nullptr;
    ExecutorCreateInputDescFn fnExecutorCreateInputDesc = nullptr;
    ExecutorCreateOutputDescFn fnExecutorCreateOutputDesc = nullptr;
    ExecutorRunSyncFn fnExecutorRunSync = nullptr;
    TensorDescGetByteSizeFn fnTensorDescGetByteSize = nullptr;
    TensorDescDestroyFn fnTensorDescDestroy = nullptr;
    TensorCreateFn fnTensorCreate = nullptr;
    TensorDestroyFn fnTensorDestroy = nullptr;
    TensorGetDataBufferFn fnTensorGetDataBuffer = nullptr;
    HiAISetBandModeFn fnHiaiSetBandMode = nullptr;
    HiAICheckCompatBufFn fnHiaiCheckCompatBuf = nullptr;

    HclFoundationGetSymFn fnFoundationGetSym = nullptr;
    HclGetVersionFn hclGetVersion = nullptr;
    HclRestoreBufFn hclRestoreBuf = nullptr;
    HclRestoreFileFn hclRestoreFile = nullptr;
    HclBuiltDestroyFn hclBuiltDestroy = nullptr;
    HclBuiltCheckCompatFn hclBuiltCheckCompat = nullptr;
    HclBuiltGetTensorNumFn hclBuiltGetInNum = nullptr;
    HclBuiltGetTensorNumFn hclBuiltGetOutNum = nullptr;
    HclBuiltGetDescFn hclBuiltGetInDesc = nullptr;
    HclBuiltGetDescFn hclBuiltGetOutDesc = nullptr;
    HclInitOptsCreateFn hclInitOptsCreate = nullptr;
    HclInitOptsDestroyFn hclInitOptsDestroy = nullptr;
    HclInitOptsSetIntFn hclInitOptsSetPerf = nullptr;
    HclInitOptsSetIntFn hclInitOptsSetBand = nullptr;
    HclMgrCreateFn hclMgrCreate = nullptr;
    HclMgrDestroyFn hclMgrDestroy = nullptr;
    HclMgrInitFn hclMgrInit = nullptr;
    HclMgrSetPrioFn hclMgrSetPrio = nullptr;
    HclMgrDeinitFn hclMgrDeinit = nullptr;
    HclMgrRunFn hclMgrRun = nullptr;
    HclBufCreateFn hclBufCreate = nullptr;
    HclBufDestroyFn hclBufDestroy = nullptr;
    HclBufGetDataFn hclBufGetData = nullptr;
    HclDescGetByteSizeFn hclDescGetByteSize = nullptr;
    HclDescDestroyFn hclDescDestroy = nullptr;

    const char* driverName() const;
    bool isLoaded() const { return kind != DriverKind::None; }
    bool hasBandMode() const;
    static std::string joinLibDir(const std::string& dir, const char* libName);
    bool loadOhosNnrt(const char* explicitLib, const std::string& runtimeDir);
    void* openEnhancePlugin(const char* pluginLib, const std::string& runtimeDir = {});
    void* lookupHclRaw(const char* hclName, const char* mrName) const;
    bool loadHiaiHcl(const char* explicitLib, const std::string& runtimeDir);
    bool load(bool quiet = false, const std::string& runtimeDir = {});
    int fastCheckBufferCompatHint(const void* data, size_t size) const;
    OH_NN_ReturnCode getAllDevicesID(const size_t** allDevicesID, uint32_t* deviceCount);
    OH_NN_ReturnCode getDeviceName(size_t deviceID, const char** name);
    OH_NNCompilation* constructWithBuffer(const void* buffer, size_t length);
    OH_NNCompilation* constructWithFile(const char* path);
    OH_NN_ReturnCode compilationSetDevice(OH_NNCompilation* comp, size_t devId);
    OH_NN_ReturnCode compilationSetPerfMode(OH_NNCompilation* comp, OH_NN_PerformanceMode mode);
    OH_NN_ReturnCode compilationSetPriority(OH_NNCompilation* comp, OH_NN_Priority prio);
    OH_NN_ReturnCode setBandMode(OH_NNCompilation* comp, int32_t bandMode);
    OH_NN_ReturnCode compilationBuild(OH_NNCompilation* comp);
    void compilationDestroy(OH_NNCompilation** comp);
    OH_NNExecutor* executorConstruct(OH_NNCompilation* comp);
    void executorDestroy(OH_NNExecutor** exec);
    NN_TensorDesc* executorCreateInputDesc(const OH_NNExecutor* exec, size_t index);
    NN_TensorDesc* executorCreateOutputDesc(const OH_NNExecutor* exec, size_t index);
    bool validateVmExecutorContract(const OH_NNExecutor* exec, size_t expectedInputs, size_t expectedBankBytes,
                                    size_t expectedCmdBytes, size_t expectedStatusBytes);
    OH_NN_ReturnCode executorRunSync(OH_NNExecutor* exec, NN_Tensor* inputs[], size_t inputCount, NN_Tensor* outputs[],
                                     size_t outputCount);
    OH_NN_ReturnCode tensorDescDestroy(NN_TensorDesc** desc);
    NN_Tensor* tensorCreate(size_t deviceID, NN_TensorDesc* desc);
    OH_NN_ReturnCode tensorDestroy(NN_Tensor** tensor);
    void* tensorGetDataBuffer(const NN_Tensor* tensor);
    ~NNRtVmApi();
};

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_NPU_DRIVER_HPP
