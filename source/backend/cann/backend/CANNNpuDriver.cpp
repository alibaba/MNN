#include "CANNNpuDriver.hpp"
#include "CANNSocOmcRegistry.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <sys/stat.h>

#include "core/Macro.h"

namespace MNN {
namespace CANN {

// -----------------------------------------------------------------------------
// Multi-SoC Hint Detection & Zlib Decompression Helpers
// -----------------------------------------------------------------------------

static std::string toLowerAscii(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

bool fileExistsNonEmpty(const std::string& path) {
    if (path.empty()) {
        return false;
    }
    struct stat st{};
    return (::stat(path.c_str(), &st) == 0 && st.st_size > 0);
}

bool resolveOmcBlobBytes(const CannOmcBlobView& blob, std::vector<uint8_t>& scratch, const uint8_t*& outData,
                         size_t& outSize) {
    outData = nullptr;
    outSize = 0;
    if (!blob.data || blob.size == 0) {
        return false;
    }
    if (!blob.isZlibCompressed) {
        outData = blob.data;
        outSize = blob.size;
        return true;
    }
    if (blob.rawSize == 0 || blob.rawSize > (64ULL << 20)) {
        return false;
    }
    using ZlibUncompressFn = int (*)(uint8_t*, unsigned long*, const uint8_t*, unsigned long);
    static std::once_flag sZOnce;
    static ZlibUncompressFn sUncompress = nullptr;
    std::call_once(sZOnce, []() {
        sUncompress = reinterpret_cast<ZlibUncompressFn>(dlsym(RTLD_DEFAULT, "uncompress"));
        if (!sUncompress) {
            const char* libs[] = {"libz.z.so", "libz.so", "libz.so.1"};
            for (const char* name : libs) {
                void* h = dlopen(name, RTLD_NOW | RTLD_LOCAL);
                if (h) {
                    sUncompress = reinterpret_cast<ZlibUncompressFn>(dlsym(h, "uncompress"));
                    if (sUncompress) {
                        break; // Keep tiny libz handle alive for process lifetime
                    }
                    dlclose(h);
                }
            }
        }
    });
    if (!sUncompress) {
        MNN_ERROR("[MNN_CANN_VM] Failed to resolve zlib uncompress for compressed embedded OMC\n");
        return false;
    }
    scratch.resize(blob.rawSize);
    unsigned long dstLen = static_cast<unsigned long>(blob.rawSize);
    const int zrc = sUncompress(scratch.data(), &dstLen, blob.data, static_cast<unsigned long>(blob.size));
    if (zrc != 0 || dstLen != static_cast<unsigned long>(blob.rawSize)) {
        MNN_ERROR("[MNN_CANN_VM] zlib uncompress failed for embedded OMC (rc=%d, len=%lu/%zu)\n", zrc, dstLen,
                  blob.rawSize);
        return false;
    }
    outData = scratch.data();
    outSize = static_cast<size_t>(dstLen);
    return true;
}

std::string detectDeviceSocHint(const std::string& runtimeDevName) {
    std::string hint;
    auto appendToken = [&](const char* s) {
        if (s && s[0]) {
            if (!hint.empty()) {
                hint += ' ';
            }
            hint += s;
        }
    };
    appendToken(std::getenv("MNN_CANN_SOC"));
    appendToken(runtimeDevName.c_str());

    // 1. Android / AOSP system properties (via libc __system_property_get)
    using SysPropGetFn = int (*)(const char*, char*);
    auto sysPropGet = reinterpret_cast<SysPropGetFn>(dlsym(RTLD_DEFAULT, "__system_property_get"));
    if (sysPropGet) {
        const char* keys[] = {"ro.board.platform", "ro.hardware", "ro.soc.model", "ro.product.board"};
        char val[128] = {};
        for (const char* k : keys) {
            std::memset(val, 0, sizeof(val));
            if (sysPropGet(k, val) > 0 && val[0]) {
                appendToken(val);
            }
        }
    }

    // 2. HarmonyOS NEXT NDK deviceinfo / parameter query (zero link dependency)
    void* devInfoLib = dlopen("libdeviceinfo_ndk.z.so", RTLD_NOW | RTLD_LOCAL);
    if (devInfoLib) {
        using GetStrFn = const char* (*)();
        const char* syms[] = {"OH_GetHardwareModel", "OH_GetHardwareProfile", "OH_GetProductModel"};
        for (const char* sym : syms) {
            auto fn = reinterpret_cast<GetStrFn>(dlsym(devInfoLib, sym));
            if (fn) {
                appendToken(fn());
            }
        }
        dlclose(devInfoLib);
    }
    void* begetLib = dlopen("libbegetutil.z.so", RTLD_NOW | RTLD_LOCAL);
    if (begetLib) {
        using GetParamFn = int (*)(const char*, const char*, char*, uint32_t);
        auto getParam = reinterpret_cast<GetParamFn>(dlsym(begetLib, "GetParameter"));
        if (getParam) {
            const char* keys[] = {"ohos.boot.hardware", "const.ohos.hardware", "const.product.hardwareversion"};
            char val[128] = {};
            for (const char* k : keys) {
                std::memset(val, 0, sizeof(val));
                if (getParam(k, "", val, sizeof(val) - 1) > 0 && val[0]) {
                    appendToken(val);
                }
            }
        }
        dlclose(begetLib);
    }
    return toLowerAscii(hint);
}

static bool socBundleMatchesHint(const CannSocVmBundle& bundle, const std::string& lowerHint) {
    if (lowerHint.empty()) {
        return false;
    }
    if (bundle.socId && lowerHint.find(toLowerAscii(bundle.socId)) != std::string::npos) {
        return true;
    }
    if (bundle.archTag && lowerHint.find(toLowerAscii(bundle.archTag)) != std::string::npos) {
        return true;
    }
    if (bundle.matchKeywords && bundle.matchKeywords[0]) {
        std::string kwList = toLowerAscii(bundle.matchKeywords);
        size_t pos = 0;
        while (pos < kwList.size()) {
            size_t comma = kwList.find(',', pos);
            if (comma == std::string::npos) {
                comma = kwList.size();
            }
            if (comma > pos) {
                std::string tok = kwList.substr(pos, comma - pos);
                if (!tok.empty() && lowerHint.find(tok) != std::string::npos) {
                    return true;
                }
            }
            pos = comma + 1;
        }
    }
    return false;
}

std::vector<size_t> buildSocCandidateOrder(const std::string& lowerHint, int cachedIdx) {
    std::vector<size_t> order;
    order.reserve(kCannNumSocBundles);
    auto pushUnique = [&](size_t idx) {
        if (idx < kCannNumSocBundles && std::find(order.begin(), order.end(), idx) == order.end()) {
            order.push_back(idx);
        }
    };
    if (cachedIdx >= 0 && static_cast<size_t>(cachedIdx) < kCannNumSocBundles) {
        pushUnique(static_cast<size_t>(cachedIdx));
    }
    for (size_t i = 0; i < kCannNumSocBundles; ++i) {
        if (socBundleMatchesHint(kCannSocBundles[i], lowerHint)) {
            pushUnique(i);
        }
    }
    for (size_t i = 0; i < kCannNumSocBundles; ++i) {
        pushUnique(i);
    }
    return order;
}

const char* NNRtVmApi::driverName() const {
    if (kind == DriverKind::OhosNnrt)
        return "OHOS_NNRt";
    if (kind == DriverKind::HiaiHcl)
        return "Android_HiAI_HCL";
    return "None";
}

bool NNRtVmApi::hasBandMode() const {
    return (kind == DriverKind::OhosNnrt && fnHiaiSetBandMode != nullptr) ||
           (kind == DriverKind::HiaiHcl && hclInitOptsSetBand != nullptr);
}

std::string NNRtVmApi::joinLibDir(const std::string& dir, const char* libName) {
    if (dir.empty())
        return libName;
    if (dir.back() == '/')
        return dir + libName;
    return dir + "/" + libName;
}

namespace {

static void* dlopenCompanion(const std::string& runtimeDir, const char* libName) {
    if (!libName || !libName[0]) {
        return nullptr;
    }
    if (!runtimeDir.empty()) {
        const std::string cand = NNRtVmApi::joinLibDir(runtimeDir, libName);
        if (void* h = dlopen(cand.c_str(), RTLD_NOW | RTLD_LOCAL)) {
            return h;
        }
    }
    return dlopen(libName, RTLD_NOW | RTLD_LOCAL);
}

static bool isAtLeastHiaiVersion(const char* ver, int req0, int req1, int req2, int req3) {
    if (!ver || !ver[0]) {
        return false;
    }
    int parts[4] = {0, 0, 0, 0};
    int parsed = 0;
    const char* p = ver;
    while (*p && parsed < 4) {
        if (!std::isdigit(static_cast<unsigned char>(*p))) {
            return false;
        }
        long val = 0;
        while (*p && std::isdigit(static_cast<unsigned char>(*p))) {
            val = val * 10L + (*p - '0');
            if (val > 100000000L) {
                val = 100000000L;
            }
            ++p;
        }
        parts[parsed++] = static_cast<int>(val);
        if (*p == '.') {
            ++p;
        } else {
            break;
        }
    }
    if (parsed < 2) {
        return false;
    }
    const int req[4] = {req0, req1, req2, req3};
    for (int i = 0; i < 4; ++i) {
        if (parts[i] != req[i]) {
            return parts[i] > req[i];
        }
    }
    return true;
}

} // namespace

bool NNRtVmApi::loadOhosNnrt(const char* explicitLib, const std::string& runtimeDir) {
    if (explicitLib && explicitLib[0]) {
        coreHandle = dlopen(explicitLib, RTLD_NOW | RTLD_LOCAL);
    } else if (!runtimeDir.empty()) {
        const std::string cand = joinLibDir(runtimeDir, "libneural_network_core.so");
        coreHandle = dlopen(cand.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
    if (!coreHandle && (!explicitLib || !explicitLib[0])) {
        coreHandle = dlopen("libneural_network_core.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (!coreHandle) {
        return false;
    }
#define LOAD_NNRT_SYM(field, name)                                          \
    do {                                                                    \
        field = reinterpret_cast<decltype(field)>(dlsym(coreHandle, name)); \
        if (!field) {                                                       \
            dlclose(coreHandle);                                            \
            coreHandle = nullptr;                                           \
            return false;                                                   \
        }                                                                   \
    } while (0)

    LOAD_NNRT_SYM(fnGetAllDevicesID, "OH_NNDevice_GetAllDevicesID");
    LOAD_NNRT_SYM(fnGetDeviceName, "OH_NNDevice_GetName");
    LOAD_NNRT_SYM(fnConstructWithBuffer, "OH_NNCompilation_ConstructWithOfflineModelBuffer");
    LOAD_NNRT_SYM(fnConstructWithFile, "OH_NNCompilation_ConstructWithOfflineModelFile");
    LOAD_NNRT_SYM(fnCompilationSetDevice, "OH_NNCompilation_SetDevice");
    LOAD_NNRT_SYM(fnCompilationSetPerfMode, "OH_NNCompilation_SetPerformanceMode");
    LOAD_NNRT_SYM(fnCompilationSetPriority, "OH_NNCompilation_SetPriority");
    LOAD_NNRT_SYM(fnCompilationBuild, "OH_NNCompilation_Build");
    LOAD_NNRT_SYM(fnCompilationDestroy, "OH_NNCompilation_Destroy");
    LOAD_NNRT_SYM(fnExecutorConstruct, "OH_NNExecutor_Construct");
    LOAD_NNRT_SYM(fnExecutorDestroy, "OH_NNExecutor_Destroy");
    LOAD_NNRT_SYM(fnExecutorCreateInputDesc, "OH_NNExecutor_CreateInputTensorDesc");
    LOAD_NNRT_SYM(fnExecutorCreateOutputDesc, "OH_NNExecutor_CreateOutputTensorDesc");
    LOAD_NNRT_SYM(fnExecutorRunSync, "OH_NNExecutor_RunSync");
    LOAD_NNRT_SYM(fnTensorDescDestroy, "OH_NNTensorDesc_Destroy");
    LOAD_NNRT_SYM(fnTensorCreate, "OH_NNTensor_Create");
    LOAD_NNRT_SYM(fnTensorDestroy, "OH_NNTensor_Destroy");
    LOAD_NNRT_SYM(fnTensorGetDataBuffer, "OH_NNTensor_GetDataBuffer");
#undef LOAD_NNRT_SYM

    fnExecutorGetInputCount = reinterpret_cast<ExecutorGetCountFn>(dlsym(coreHandle, "OH_NNExecutor_GetInputCount"));
    fnExecutorGetOutputCount = reinterpret_cast<ExecutorGetCountFn>(dlsym(coreHandle, "OH_NNExecutor_GetOutputCount"));
    fnTensorDescGetByteSize =
        reinterpret_cast<TensorDescGetByteSizeFn>(dlsym(coreHandle, "OH_NNTensorDesc_GetByteSize"));

    hiaiHandle = dlopenCompanion(runtimeDir, "libhiai_foundation.so");
    if (hiaiHandle) {
        fnHiaiSetBandMode = reinterpret_cast<HiAISetBandModeFn>(dlsym(hiaiHandle, "HMS_HiAIOptions_SetBandMode"));
        fnHiaiCheckCompatBuf =
            reinterpret_cast<HiAICheckCompatBufFn>(dlsym(hiaiHandle, "HMS_HiAICompatibility_CheckFromBuffer"));
    }
    kind = DriverKind::OhosNnrt;
    return true;
}

void* NNRtVmApi::openEnhancePlugin(const char* pluginLib, const std::string& runtimeDir) {
    if (!hiaiEnhanceHandle) {
        hiaiEnhanceHandle = dlopenCompanion(runtimeDir, "libhiai_enhance.so");
    }
    if (!hiaiEnhanceHandle) {
        return nullptr;
    }
    using GetPluginHandleFn = long (*)(const char*);
    auto fn = reinterpret_cast<GetPluginHandleFn>(dlsym(hiaiEnhanceHandle, "GetPluginSoHandleDefault"));
    // The returned handle is owned and cached internally by libhiai_enhance.so; never dlclose() it directly.
    return fn ? reinterpret_cast<void*>(fn(pluginLib)) : nullptr;
}

void* NNRtVmApi::lookupHclRaw(const char* hclName, const char* mrName) const {
    void* sym = nullptr;
    if (hclHandle) {
        if (hclName && (sym = dlsym(hclHandle, hclName)) != nullptr)
            return sym;
        if (mrName && (sym = dlsym(hclHandle, mrName)) != nullptr)
            return sym;
    }
    if (fnFoundationGetSym) {
        if (mrName && (sym = fnFoundationGetSym(mrName)) != nullptr)
            return sym;
        if (hclName && (sym = fnFoundationGetSym(hclName)) != nullptr)
            return sym;
    }
    if (hclTensorHandle) {
        if (mrName && (sym = dlsym(hclTensorHandle, mrName)) != nullptr)
            return sym;
        if (hclName && (sym = dlsym(hclTensorHandle, hclName)) != nullptr)
            return sym;
    }
    return nullptr;
}

bool NNRtVmApi::loadHiaiHcl(const char* explicitLib, const std::string& runtimeDir) {
    if (explicitLib && explicitLib[0]) {
        hclHandle = dlopen(explicitLib, RTLD_NOW | RTLD_LOCAL);
        ownsHclHandle = (hclHandle != nullptr);
    }
    const char* candidates[] = {"libai_fmk_hcl_model_runtime.so", "libhiai_hcl_model_runtime.so", "libhiai.so"};
    if (!hclHandle && !runtimeDir.empty()) {
        for (const char* c : candidates) {
            const std::string cand = joinLibDir(runtimeDir, c);
            hclHandle = dlopen(cand.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (hclHandle) {
                ownsHclHandle = true;
                break;
            }
        }
    }
    if (!hclHandle) {
        for (const char* c : candidates) {
            hclHandle = dlopen(c, RTLD_NOW | RTLD_LOCAL);
            if (hclHandle) {
                ownsHclHandle = true;
                break;
            }
        }
    }
    if (!hclHandle) {
        hclHandle = openEnhancePlugin("libhiai_hcl_model_runtime.so", runtimeDir);
        ownsHclHandle = false;
    }
    if (!hclHandle) {
        return false;
    }

    hclTensorHandle = dlopenCompanion(runtimeDir, "libai_fmk_tensor.so");
    if (hclTensorHandle) {
        ownsHclTensorHandle = true;
    } else {
        hclTensorHandle = openEnhancePlugin("libai_fmk_tensor.so", runtimeDir);
        ownsHclTensorHandle = false;
    }

    fnFoundationGetSym = reinterpret_cast<HclFoundationGetSymFn>(dlsym(hclHandle, "HIAI_Foundation_GetSymbol"));
    auto fnIsNpu = reinterpret_cast<HclIsNpuSupportFn>(dlsym(hclHandle, "HIAI_Foundation_IsNpuSupport"));
    if (fnIsNpu && fnIsNpu() == 0) {
        return false;
    }

    hclGetVersion = reinterpret_cast<HclGetVersionFn>(lookupHclRaw("HIAI_MR_GetVersion", "HIAI_MR_GetVersion"));
    if (hclGetVersion) {
        const char* ver = hclGetVersion();
        if (!isAtLeastHiaiVersion(ver, 100, 600, 0, 0)) {
            return false;
        }
        hclDevName = std::string("HIAI_HCL_") + ver;
    }

    hclRestoreBuf =
        reinterpret_cast<HclRestoreBufFn>(lookupHclRaw("HIAI_HCL_BuiltModel_Restore", "HIAI_MR_BuiltModel_Restore"));
    hclRestoreFile = reinterpret_cast<HclRestoreFileFn>(
        lookupHclRaw("HIAI_HCL_BuiltModel_RestoreFromFile", "HIAI_MR_BuiltModel_RestoreFromFile"));
    hclBuiltDestroy =
        reinterpret_cast<HclBuiltDestroyFn>(lookupHclRaw("HIAI_HCL_BuiltModel_Destroy", "HIAI_MR_BuiltModel_Destroy"));
    hclBuiltCheckCompat = reinterpret_cast<HclBuiltCheckCompatFn>(
        lookupHclRaw("HIAI_HCL_BuiltModel_CheckCompatibility", "HIAI_MR_BuiltModel_CheckCompatibility"));
    hclBuiltGetInNum = reinterpret_cast<HclBuiltGetTensorNumFn>(
        lookupHclRaw("HIAI_HCL_BuiltModel_GetInputTensorNum", "HIAI_MR_BuiltModel_GetInputTensorNum"));
    hclBuiltGetOutNum = reinterpret_cast<HclBuiltGetTensorNumFn>(
        lookupHclRaw("HIAI_HCL_BuiltModel_GetOutputTensorNum", "HIAI_MR_BuiltModel_GetOutputTensorNum"));
    hclBuiltGetInDesc = reinterpret_cast<HclBuiltGetDescFn>(
        lookupHclRaw("HIAI_HCL_BuiltModel_GetInputTensorDesc", "HIAI_MR_BuiltModel_GetInputTensorDesc"));
    hclBuiltGetOutDesc = reinterpret_cast<HclBuiltGetDescFn>(
        lookupHclRaw("HIAI_HCL_BuiltModel_GetOutputTensorDesc", "HIAI_MR_BuiltModel_GetOutputTensorDesc"));

    hclInitOptsCreate = reinterpret_cast<HclInitOptsCreateFn>(
        lookupHclRaw("HIAI_HCL_ModelInitOptions_Create", "HIAI_MR_ModelInitOptions_Create"));
    hclInitOptsDestroy = reinterpret_cast<HclInitOptsDestroyFn>(
        lookupHclRaw("HIAI_HCL_ModelInitOptions_Destroy", "HIAI_MR_ModelInitOptions_Destroy"));
    hclInitOptsSetPerf = reinterpret_cast<HclInitOptsSetIntFn>(
        lookupHclRaw("HIAI_HCL_ModelInitOptions_SetPerfMode", "HIAI_MR_ModelInitOptions_SetPerfMode"));
    hclInitOptsSetBand = reinterpret_cast<HclInitOptsSetIntFn>(
        lookupHclRaw("HIAI_HCL_ModelInitOptions_SetBandMode", "HIAI_MR_ModelInitOptions_SetBandMode"));

    hclMgrCreate =
        reinterpret_cast<HclMgrCreateFn>(lookupHclRaw("HIAI_HCL_ModelManager_Create", "HIAI_MR_ModelManager_Create"));
    hclMgrDestroy = reinterpret_cast<HclMgrDestroyFn>(
        lookupHclRaw("HIAI_HCL_ModelManager_Destroy", "HIAI_MR_ModelManager_Destroy"));
    hclMgrInit =
        reinterpret_cast<HclMgrInitFn>(lookupHclRaw("HIAI_HCL_ModelManager_InitV2", "HIAI_MR_ModelManager_InitV2"));
    if (!hclMgrInit) {
        hclMgrInit =
            reinterpret_cast<HclMgrInitFn>(lookupHclRaw("HIAI_HCL_ModelManager_Init", "HIAI_MR_ModelManager_Init"));
    }
    hclMgrSetPrio = reinterpret_cast<HclMgrSetPrioFn>(
        lookupHclRaw("HIAI_HCL_ModelManager_SetPriority", "HIAI_MR_ModelManager_SetPriority"));
    hclMgrDeinit =
        reinterpret_cast<HclMgrDeinitFn>(lookupHclRaw("HIAI_HCL_ModelManager_Deinit", "HIAI_MR_ModelManager_Deinit"));
    hclMgrRun =
        reinterpret_cast<HclMgrRunFn>(lookupHclRaw("HIAI_HCL_ModelManager_RunV3", "HIAI_MR_ModelManager_RunV3"));
    if (!hclMgrRun) {
        hclMgrRun =
            reinterpret_cast<HclMgrRunFn>(lookupHclRaw("HIAI_HCL_ModelManager_Run", "HIAI_MR_ModelManager_Run"));
    }

    hclBufCreate = reinterpret_cast<HclBufCreateFn>(lookupHclRaw("HIAI_MR_NDTensorBuffer_CreateFromNDTensorDesc",
                                                                 "HIAI_HCL_NDTensorBuffer_CreateFromNDTensorDesc"));
    hclBufDestroy = reinterpret_cast<HclBufDestroyFn>(
        lookupHclRaw("HIAI_MR_NDTensorBuffer_Destroy", "HIAI_HCL_NDTensorBuffer_Destroy"));
    hclBufGetData = reinterpret_cast<HclBufGetDataFn>(
        lookupHclRaw("HIAI_MR_NDTensorBuffer_GetData", "HIAI_HCL_NDTensorBuffer_GetData"));
    hclDescGetByteSize = reinterpret_cast<HclDescGetByteSizeFn>(
        lookupHclRaw("HIAI_NDTensorDesc_GetByteSize", "HIAI_NDTensorDesc_GetByteSize"));
    if (!hclDescGetByteSize) {
        hclDescGetByteSize =
            reinterpret_cast<HclDescGetByteSizeFn>(dlsym(RTLD_DEFAULT, "HIAI_NDTensorDesc_GetByteSize"));
    }
    hclDescDestroy =
        reinterpret_cast<HclDescDestroyFn>(lookupHclRaw("HIAI_NDTensorDesc_Destroy", "HIAI_NDTensorDesc_Destroy"));
    if (!hclDescDestroy) {
        hclDescDestroy = reinterpret_cast<HclDescDestroyFn>(dlsym(RTLD_DEFAULT, "HIAI_NDTensorDesc_Destroy"));
    }

    const bool ok = hclRestoreBuf && hclBuiltDestroy && hclBuiltGetInDesc && hclBuiltGetOutDesc && hclInitOptsCreate &&
                    hclInitOptsDestroy && hclInitOptsSetPerf && hclMgrCreate && hclMgrDestroy && hclMgrInit &&
                    hclMgrDeinit && hclMgrRun && hclBufCreate && hclBufDestroy && hclBufGetData && hclDescDestroy;
    if (!ok) {
        return false;
    }
    kind = DriverKind::HiaiHcl;
    return true;
}

bool NNRtVmApi::load(bool quiet, const std::string& runtimeDir) {
    const char* explicitLib = std::getenv("MNN_CANN_RUNTIME_LIB");
    if (loadOhosNnrt(explicitLib, runtimeDir)) {
        return true;
    }
    if (loadHiaiHcl(explicitLib, runtimeDir)) {
        return true;
    }
    if (!quiet) {
        MNN_ERROR("[MNN_CANN_VM] Neither OHOS NNRt (libneural_network_core.so) nor HiAI HCL runtime is available\n");
    }
    return false;
}

// Soft fast pre-check (returns -1 if fast check API unavailable, 1 if compatible, 0 if incompatible)
int NNRtVmApi::fastCheckBufferCompatHint(const void* data, size_t size) const {
    if (!data || size == 0)
        return 0;
    if (kind == DriverKind::OhosNnrt && fnHiaiCheckCompatBuf) {
        return (fnHiaiCheckCompatBuf(data, size) == 0) ? 1 : -1;
    }
    return -1;
}

OH_NN_ReturnCode NNRtVmApi::getAllDevicesID(const size_t** allDevicesID, uint32_t* deviceCount) {
    if (kind == DriverKind::OhosNnrt) {
        return fnGetAllDevicesID(allDevicesID, deviceCount);
    }
    if (kind == DriverKind::HiaiHcl) {
        *allDevicesID = &hclSyntheticDevId;
        *deviceCount = 1;
        return OH_NN_SUCCESS;
    }
    return OH_NN_UNAVAILABLE_DEVICE;
}

OH_NN_ReturnCode NNRtVmApi::getDeviceName(size_t deviceID, const char** name) {
    if (kind == DriverKind::OhosNnrt) {
        return fnGetDeviceName(deviceID, name);
    }
    if (kind == DriverKind::HiaiHcl) {
        *name = hclDevName.c_str();
        return OH_NN_SUCCESS;
    }
    return OH_NN_UNAVAILABLE_DEVICE;
}

OH_NNCompilation* NNRtVmApi::constructWithBuffer(const void* buffer, size_t length) {
    if (kind == DriverKind::OhosNnrt) {
        return fnConstructWithBuffer(buffer, length);
    }
    if (kind == DriverKind::HiaiHcl && hclRestoreBuf) {
        void* bm = hclRestoreBuf(buffer, length);
        if (!bm)
            return nullptr;
        auto* wrap = new HclCompWrap();
        wrap->builtModel = bm;
        return reinterpret_cast<OH_NNCompilation*>(wrap);
    }
    return nullptr;
}

OH_NNCompilation* NNRtVmApi::constructWithFile(const char* path) {
    if (kind == DriverKind::OhosNnrt) {
        return fnConstructWithFile(path);
    }
    if (kind == DriverKind::HiaiHcl) {
        auto* wrap = new HclCompWrap();
        if (hclRestoreFile) {
            wrap->builtModel = hclRestoreFile(path);
        } else if (hclRestoreBuf && path) {
            FILE* fp = std::fopen(path, "rb");
            if (fp) {
                std::fseek(fp, 0, SEEK_END);
                const long sz = std::ftell(fp);
                std::fseek(fp, 0, SEEK_SET);
                if (sz > 0 && sz <= (64L << 20)) {
                    wrap->modelBuf.resize(static_cast<size_t>(sz));
                    if (std::fread(wrap->modelBuf.data(), 1, wrap->modelBuf.size(), fp) == wrap->modelBuf.size()) {
                        wrap->builtModel = hclRestoreBuf(wrap->modelBuf.data(), wrap->modelBuf.size());
                    }
                }
                std::fclose(fp);
            }
        }
        if (!wrap->builtModel) {
            delete wrap;
            return nullptr;
        }
        return reinterpret_cast<OH_NNCompilation*>(wrap);
    }
    return nullptr;
}

OH_NN_ReturnCode NNRtVmApi::compilationSetDevice(OH_NNCompilation* comp, size_t devId) {
    if (kind == DriverKind::OhosNnrt) {
        return fnCompilationSetDevice(comp, devId);
    }
    return comp ? OH_NN_SUCCESS : OH_NN_NULL_PTR;
}

OH_NN_ReturnCode NNRtVmApi::compilationSetPerfMode(OH_NNCompilation* comp, OH_NN_PerformanceMode mode) {
    if (kind == DriverKind::OhosNnrt) {
        return fnCompilationSetPerfMode(comp, mode);
    }
    if (kind == DriverKind::HiaiHcl && comp) {
        reinterpret_cast<HclCompWrap*>(comp)->perfMode = static_cast<int32_t>(mode);
        return OH_NN_SUCCESS;
    }
    return OH_NN_NULL_PTR;
}

OH_NN_ReturnCode NNRtVmApi::compilationSetPriority(OH_NNCompilation* comp, OH_NN_Priority prio) {
    if (kind == DriverKind::OhosNnrt) {
        return fnCompilationSetPriority(comp, prio);
    }
    if (kind == DriverKind::HiaiHcl && comp) {
        // HiAI HCL non-preemptive priority range: HIGH=5, MIDDLE=6, LOW=7
        int32_t hclPrio = 5;
        if (prio == OH_NN_PRIORITY_MEDIUM)
            hclPrio = 6;
        else if (prio == OH_NN_PRIORITY_LOW)
            hclPrio = 7;
        reinterpret_cast<HclCompWrap*>(comp)->priority = hclPrio;
        return OH_NN_SUCCESS;
    }
    return OH_NN_NULL_PTR;
}

OH_NN_ReturnCode NNRtVmApi::setBandMode(OH_NNCompilation* comp, int32_t bandMode) {
    if (kind == DriverKind::OhosNnrt && fnHiaiSetBandMode) {
        return fnHiaiSetBandMode(comp, bandMode);
    }
    if (kind == DriverKind::HiaiHcl && comp) {
        reinterpret_cast<HclCompWrap*>(comp)->bandMode = bandMode;
        return OH_NN_SUCCESS;
    }
    return OH_NN_UNSUPPORTED;
}

OH_NN_ReturnCode NNRtVmApi::compilationBuild(OH_NNCompilation* comp) {
    if (kind == DriverKind::OhosNnrt) {
        return fnCompilationBuild(comp);
    }
    if (kind == DriverKind::HiaiHcl && comp) {
        auto* wrap = reinterpret_cast<HclCompWrap*>(comp);
        if (!wrap->builtModel)
            return OH_NN_FAILED;
        if (hclBuiltCheckCompat) {
            int32_t compat = 1;
            if (hclBuiltCheckCompat(wrap->builtModel, &compat) != 0 || compat != 0) {
                return OH_NN_UNSUPPORTED;
            }
        }
        return OH_NN_SUCCESS;
    }
    return OH_NN_NULL_PTR;
}

void NNRtVmApi::compilationDestroy(OH_NNCompilation** comp) {
    if (!comp || !*comp)
        return;
    if (kind == DriverKind::OhosNnrt) {
        fnCompilationDestroy(comp);
        return;
    }
    if (kind == DriverKind::HiaiHcl) {
        auto* wrap = reinterpret_cast<HclCompWrap*>(*comp);
        if (wrap->builtModel && hclBuiltDestroy) {
            hclBuiltDestroy(&wrap->builtModel);
        }
        delete wrap;
        *comp = nullptr;
    }
}

OH_NNExecutor* NNRtVmApi::executorConstruct(OH_NNCompilation* comp) {
    if (kind == DriverKind::OhosNnrt) {
        return fnExecutorConstruct(comp);
    }
    if (kind == DriverKind::HiaiHcl && comp) {
        auto* cwrap = reinterpret_cast<HclCompWrap*>(comp);
        if (!cwrap->builtModel)
            return nullptr;
        void* mgr = hclMgrCreate();
        if (!mgr)
            return nullptr;
        void* opts = hclInitOptsCreate();
        if (!opts) {
            hclMgrDestroy(&mgr);
            return nullptr;
        }
        hclInitOptsSetPerf(opts, cwrap->perfMode);
        if (hclInitOptsSetBand && cwrap->bandMode > 0) {
            hclInitOptsSetBand(opts, cwrap->bandMode);
        }
        const int32_t initRc = hclMgrInit(mgr, opts, cwrap->builtModel, nullptr);
        hclInitOptsDestroy(&opts);
        if (initRc != 0) {
            hclMgrDestroy(&mgr);
            return nullptr;
        }
        if (hclMgrSetPrio) {
            (void)hclMgrSetPrio(mgr, cwrap->priority);
        }
        auto* ewrap = new HclExecWrap();
        ewrap->builtModel = cwrap->builtModel;
        cwrap->builtModel = nullptr; // Ownership transferred to HclExecWrap
        ewrap->manager = mgr;
        ewrap->inited = true;
        return reinterpret_cast<OH_NNExecutor*>(ewrap);
    }
    return nullptr;
}

void NNRtVmApi::executorDestroy(OH_NNExecutor** exec) {
    if (!exec || !*exec)
        return;
    if (kind == DriverKind::OhosNnrt) {
        fnExecutorDestroy(exec);
        return;
    }
    if (kind == DriverKind::HiaiHcl) {
        auto* ewrap = reinterpret_cast<HclExecWrap*>(*exec);
        if (ewrap->manager) {
            if (ewrap->inited && hclMgrDeinit) {
                (void)hclMgrDeinit(ewrap->manager);
            }
            if (hclMgrDestroy) {
                hclMgrDestroy(&ewrap->manager);
            }
        }
        if (ewrap->builtModel && hclBuiltDestroy) {
            hclBuiltDestroy(&ewrap->builtModel);
        }
        delete ewrap;
        *exec = nullptr;
    }
}

NN_TensorDesc* NNRtVmApi::executorCreateInputDesc(const OH_NNExecutor* exec, size_t index) {
    if (kind == DriverKind::OhosNnrt) {
        return fnExecutorCreateInputDesc(exec, index);
    }
    if (kind == DriverKind::HiaiHcl && exec) {
        const auto* ewrap = reinterpret_cast<const HclExecWrap*>(exec);
        return reinterpret_cast<NN_TensorDesc*>(hclBuiltGetInDesc(ewrap->builtModel, index));
    }
    return nullptr;
}

NN_TensorDesc* NNRtVmApi::executorCreateOutputDesc(const OH_NNExecutor* exec, size_t index) {
    if (kind == DriverKind::OhosNnrt) {
        return fnExecutorCreateOutputDesc(exec, index);
    }
    if (kind == DriverKind::HiaiHcl && exec) {
        const auto* ewrap = reinterpret_cast<const HclExecWrap*>(exec);
        return reinterpret_cast<NN_TensorDesc*>(hclBuiltGetOutDesc(ewrap->builtModel, index));
    }
    return nullptr;
}

bool NNRtVmApi::validateVmExecutorContract(const OH_NNExecutor* exec, size_t expectedInputs, size_t expectedBankBytes,
                                           size_t expectedCmdBytes, size_t expectedStatusBytes) {
    if (!exec || expectedInputs < 2) {
        return false;
    }
    if (kind == DriverKind::OhosNnrt) {
        if (fnExecutorGetInputCount && fnExecutorGetOutputCount) {
            size_t inCnt = 0, outCnt = 0;
            if (fnExecutorGetInputCount(exec, &inCnt) != OH_NN_SUCCESS ||
                fnExecutorGetOutputCount(exec, &outCnt) != OH_NN_SUCCESS || inCnt != expectedInputs || outCnt != 1) {
                MNN_ERROR(
                    "[MNN_CANN_VM] OMC tensor count mismatch: inputs=%zu (expected %zu) outputs=%zu (expected 1)\n",
                    inCnt, expectedInputs, outCnt);
                return false;
            }
        }
    } else if (kind == DriverKind::HiaiHcl) {
        const auto* ewrap = reinterpret_cast<const HclExecWrap*>(exec);
        if (hclBuiltGetInNum && hclBuiltGetOutNum) {
            const int32_t inCnt = hclBuiltGetInNum(ewrap->builtModel);
            const int32_t outCnt = hclBuiltGetOutNum(ewrap->builtModel);
            if (inCnt != static_cast<int32_t>(expectedInputs) || outCnt != 1) {
                MNN_ERROR("[MNN_CANN_VM] HCL OMC tensor count mismatch: inputs=%d (expected %zu) outputs=%d\n", inCnt,
                          expectedInputs, outCnt);
                return false;
            }
        }
    }

    auto queryDescBytes = [&](NN_TensorDesc* desc, size_t& outBytes) -> bool {
        outBytes = 0;
        if (!desc) {
            return false;
        }
        if (kind == DriverKind::OhosNnrt && fnTensorDescGetByteSize) {
            return fnTensorDescGetByteSize(desc, &outBytes) == OH_NN_SUCCESS;
        }
        if (kind == DriverKind::HiaiHcl && hclDescGetByteSize) {
            outBytes = hclDescGetByteSize(reinterpret_cast<const void*>(desc));
            return outBytes > 0;
        }
        // Descriptor exists even if optional byte-size query symbol is absent on older ROM
        outBytes = (size_t)-1;
        return true;
    };

    for (size_t i = 0; i < expectedInputs; ++i) {
        NN_TensorDesc* d = executorCreateInputDesc(exec, i);
        if (!d) {
            MNN_ERROR("[MNN_CANN_VM] OMC missing input tensor descriptor %zu\n", i);
            return false;
        }
        size_t bsz = 0;
        const size_t minReq = (i + 1 == expectedInputs) ? expectedCmdBytes : expectedBankBytes;
        const bool ok = queryDescBytes(d, bsz) && (bsz == (size_t)-1 || bsz == minReq);
        tensorDescDestroy(&d);
        if (!ok) {
            MNN_ERROR("[MNN_CANN_VM] OMC input[%zu] byte size mismatch: got=%zu expected=%zu\n", i, bsz, minReq);
            return false;
        }
    }

    NN_TensorDesc* outD = executorCreateOutputDesc(exec, 0);
    if (!outD) {
        MNN_ERROR("[MNN_CANN_VM] OMC missing output[0] status tensor descriptor\n");
        return false;
    }
    size_t outBsz = 0;
    const bool outOk = queryDescBytes(outD, outBsz) && (outBsz == (size_t)-1 || outBsz >= expectedStatusBytes);
    tensorDescDestroy(&outD);
    if (!outOk) {
        MNN_ERROR("[MNN_CANN_VM] OMC output[0] byte size mismatch: got=%zu expected>=%zu\n", outBsz,
                  expectedStatusBytes);
        return false;
    }
    return true;
}

OH_NN_ReturnCode NNRtVmApi::executorRunSync(OH_NNExecutor* exec, NN_Tensor* inputs[], size_t inputCount,
                                            NN_Tensor* outputs[], size_t outputCount) {
    if (kind == DriverKind::OhosNnrt) {
        return fnExecutorRunSync(exec, inputs, inputCount, outputs, outputCount);
    }
    if (kind == DriverKind::HiaiHcl && exec) {
        auto* ewrap = reinterpret_cast<HclExecWrap*>(exec);
        const int32_t rc = hclMgrRun(ewrap->manager, reinterpret_cast<void**>(inputs), static_cast<int32_t>(inputCount),
                                     reinterpret_cast<void**>(outputs), static_cast<int32_t>(outputCount));
        return (rc == 0) ? OH_NN_SUCCESS : OH_NN_FAILED;
    }
    return OH_NN_NULL_PTR;
}

OH_NN_ReturnCode NNRtVmApi::tensorDescDestroy(NN_TensorDesc** desc) {
    if (!desc || !*desc)
        return OH_NN_SUCCESS;
    if (kind == DriverKind::OhosNnrt) {
        return fnTensorDescDestroy(desc);
    }
    if (kind == DriverKind::HiaiHcl) {
        void* raw = reinterpret_cast<void*>(*desc);
        hclDescDestroy(&raw);
        *desc = nullptr;
        return OH_NN_SUCCESS;
    }
    return OH_NN_FAILED;
}

NN_Tensor* NNRtVmApi::tensorCreate(size_t deviceID, NN_TensorDesc* desc) {
    if (kind == DriverKind::OhosNnrt) {
        return fnTensorCreate(deviceID, desc);
    }
    if (kind == DriverKind::HiaiHcl && desc) {
        return reinterpret_cast<NN_Tensor*>(hclBufCreate(reinterpret_cast<const void*>(desc)));
    }
    return nullptr;
}

OH_NN_ReturnCode NNRtVmApi::tensorDestroy(NN_Tensor** tensor) {
    if (!tensor || !*tensor)
        return OH_NN_SUCCESS;
    if (kind == DriverKind::OhosNnrt) {
        return fnTensorDestroy(tensor);
    }
    if (kind == DriverKind::HiaiHcl) {
        void* raw = reinterpret_cast<void*>(*tensor);
        hclBufDestroy(&raw);
        *tensor = nullptr;
        return OH_NN_SUCCESS;
    }
    return OH_NN_FAILED;
}

void* NNRtVmApi::tensorGetDataBuffer(const NN_Tensor* tensor) {
    if (kind == DriverKind::OhosNnrt) {
        return fnTensorGetDataBuffer(tensor);
    }
    if (kind == DriverKind::HiaiHcl && tensor) {
        return hclBufGetData(reinterpret_cast<const void*>(tensor));
    }
    return nullptr;
}

NNRtVmApi::~NNRtVmApi() {
    if (hiaiHandle) {
        dlclose(hiaiHandle);
        hiaiHandle = nullptr;
    }
    if (coreHandle) {
        dlclose(coreHandle);
        coreHandle = nullptr;
    }
    if (ownsHclTensorHandle && hclTensorHandle) {
        dlclose(hclTensorHandle);
    }
    hclTensorHandle = nullptr;
    ownsHclTensorHandle = false;
    if (ownsHclHandle && hclHandle) {
        dlclose(hclHandle);
    }
    hclHandle = nullptr;
    ownsHclHandle = false;
    if (hiaiEnhanceHandle) {
        dlclose(hiaiEnhanceHandle);
        hiaiEnhanceHandle = nullptr;
    }
}

} // namespace CANN
} // namespace MNN
