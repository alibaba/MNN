#ifndef MNN_CANN_BACKEND_CONFIG_HPP
#define MNN_CANN_BACKEND_CONFIG_HPP

#include "../include/MNNCannBackend.h"
#include <MNN/ErrorCode.hpp>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include "core/Backend.hpp"

namespace MNN {

inline void cannDiagnostic(MNNCannDiagnosticsV1* out, MNNCannStage stage, ErrorCode code, const char* message,
                           int64_t nativeCode = 0) {
    if (out == nullptr || out->structSize < sizeof(*out) || out->version != MNN_CANN_CONFIG_VERSION)
        return;
    out->stage = stage;
    out->code = code;
    out->nativeCode = nativeCode;
    std::snprintf(out->message, sizeof(out->message), "%s", message == nullptr ? "" : message);
}

struct CannBackendOptions {
    BackendConfig config;
    MNNCannBackendConfigV1 view = {};
    bool explicitConfig = false;
    std::string runtimeLibraryDirectory;
    std::string acceleratorResourceDirectory;
    uint32_t maxKvSeqLen = 0;
    MNNCannDiagnosticsV1* diagnostics = nullptr;

    void report(MNNCannStage stage, ErrorCode code, const char* message, int64_t nativeCode = 0) const {
        cannDiagnostic(diagnostics, stage, code, message, nativeCode);
    }
    void ready() const {
        if (diagnostics != nullptr && diagnostics->structSize >= sizeof(*diagnostics) &&
            diagnostics->version == MNN_CANN_CONFIG_VERSION) {
            ++diagnostics->readyCount;
        }
        report(MNN_CANN_STAGE_RESIZE, NO_ERROR, "CANN VM session ready");
    }
};

inline MNNCannStatus validateCannConfig(const MNNCannBackendConfigV1* config) {
    if (config == nullptr || config->structSize < sizeof(*config) || config->version != MNN_CANN_CONFIG_VERSION) {
        return MNN_CANN_STATUS_INVALID_ARGUMENT;
    }
    if (config->maxKvSeqLen != 0 && (config->maxKvSeqLen < 128 || config->maxKvSeqLen > 32768)) {
        cannDiagnostic(config->diagnostics, MNN_CANN_STAGE_CONFIG, NOT_SUPPORT,
                       "Unsupported CANN maxKvSeqLen (expected 0 or 128..32768)");
        return MNN_CANN_STATUS_UNSUPPORTED_OPTION;
    }
    if (config->diagnostics != nullptr && (config->diagnostics->structSize < sizeof(MNNCannDiagnosticsV1) ||
                                           config->diagnostics->version != MNN_CANN_CONFIG_VERSION)) {
        return MNN_CANN_STATUS_INVALID_ARGUMENT;
    }
    return MNN_CANN_STATUS_SUCCESS;
}

inline std::shared_ptr<CannBackendOptions> copyCannOptions(const Backend::Info& info) {
    std::shared_ptr<CannBackendOptions> out(new CannBackendOptions);
    if (info.user != nullptr)
        out->config = *info.user;
    if (info.type != MNN_FORWARD_CANN || info.user == nullptr || info.user->sharedContext == nullptr) {
        out->config.sharedContext = nullptr;
        return out;
    }
    const auto* config = static_cast<const MNNCannBackendConfigV1*>(info.user->sharedContext);
    if (validateCannConfig(config) != MNN_CANN_STATUS_SUCCESS)
        return nullptr;
    const auto copy = [](const char* value) { return value == nullptr ? std::string() : std::string(value); };
    out->explicitConfig = true;
    out->runtimeLibraryDirectory = copy(config->runtimeLibraryDirectory);
    out->acceleratorResourceDirectory = copy(config->acceleratorResourceDirectory);
    out->maxKvSeqLen = config->maxKvSeqLen;
    out->diagnostics = config->diagnostics;
    out->view = *config;
    out->view.runtimeLibraryDirectory = out->runtimeLibraryDirectory.c_str();
    out->view.acceleratorResourceDirectory = out->acceleratorResourceDirectory.c_str();
    out->config.sharedContext = &out->view;
    return out;
}

} // namespace MNN
#endif
