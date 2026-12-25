#ifndef MNN_CANN_PLUGIN_HPP
#define MNN_CANN_PLUGIN_HPP

#include "MNNCannBackend.h"
#include <mutex>
#include <string>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace MNN {
/** Load the CANN plugin once. A successful handle remains loaded for MNN's lifetime. */
inline const MNNCannBackendApiV1* loadCannBackendPlugin(std::string* error = nullptr,
                                                        const char* libraryPath = nullptr) {
#if defined(_WIN32)
    (void)libraryPath;
    if (error)
        *error = "CANN plugin is supported only on HarmonyOS / Android arm64";
    return nullptr;
#else
    struct State {
        std::mutex mutex;
        void* handle = nullptr;
        const MNNCannBackendApiV1* api = nullptr;
    };
    static State* state = new State;
    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->api != nullptr)
        return state->api;
    const char* library = (libraryPath != nullptr && libraryPath[0] != '\0') ? libraryPath : "libMNN_Backend_CANN.so";
    void* handle = dlopen(library, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* reason = dlerror();
        if (error)
            *error = std::string("Could not load ") + library + ": " + (reason ? reason : "unknown error");
        return nullptr;
    }
    const auto getApi = reinterpret_cast<MNNGetCannBackendApiV1Fn>(dlsym(handle, "MNNGetCannBackendApiV1"));
    const auto* api = getApi ? getApi() : nullptr;
    if (api == nullptr || api->structSize < sizeof(*api) || api->abiVersion != MNN_CANN_PLUGIN_ABI_VERSION ||
        api->forwardType != MNN_FORWARD_CANN || api->registerRuntime == nullptr || api->validateModel == nullptr) {
        if (error)
            *error = std::string("Invalid CANN plugin ABI: ") + library;
        dlclose(handle);
        return nullptr;
    }
    state->handle = handle;
    state->api = api;
    return api;
#endif
}
} // namespace MNN
#endif
