#ifndef MNN_CANN_SESSION_HPP
#define MNN_CANN_SESSION_HPP

#include "MNNCannBackend.h"
#include <MNN/ErrorCode.hpp>
#include <MNN/Interpreter.hpp>
#include <string>
#include <vector>

namespace MNN {
struct CannSessionResult {
    Session* session = nullptr;
    ErrorCode code = NO_ERROR;
    std::string message;
};

/** Create one CANN Session (with optional CPU/OpenCL backupType); config and diagnostics outlive it. */
inline CannSessionResult createCannSession(Interpreter* interpreter, const ScheduleConfig& schedule,
                                           const MNNCannBackendApiV1* api) {
    CannSessionResult result;
    const auto fail = [&result](ErrorCode code, const std::string& message) {
        result.code = code;
        result.message = message;
        return result;
    };
    if (interpreter == nullptr || api == nullptr || api->structSize < sizeof(*api) ||
        api->abiVersion != MNN_CANN_PLUGIN_ABI_VERSION || api->forwardType != MNN_FORWARD_CANN ||
        api->registerRuntime == nullptr || api->validateModel == nullptr || schedule.type != MNN_FORWARD_CANN ||
        schedule.backendConfig == nullptr || schedule.backendConfig->sharedContext == nullptr) {
        return fail(INVALID_VALUE, "CANN plugin session requires matching plugin ABI and MNNCannBackendConfigV1");
    }
    const auto* config = static_cast<const MNNCannBackendConfigV1*>(schedule.backendConfig->sharedContext);
    auto* diagnostics = config->diagnostics;
    if (config->structSize < sizeof(*config) || config->version != MNN_CANN_CONFIG_VERSION || diagnostics == nullptr ||
        diagnostics->structSize < sizeof(*diagnostics) || diagnostics->version != MNN_CANN_CONFIG_VERSION) {
        return fail(INVALID_VALUE, "Invalid CANN configuration/diagnostics header");
    }
    diagnostics->code = NO_ERROR;
    diagnostics->readyCount = 0;
    diagnostics->message[0] = '\0';
    const auto model = interpreter->getModelBuffer();
    if (model.first != nullptr && model.second > 0) {
        if (api->validateModel(config, model.first, model.second) != MNN_CANN_STATUS_SUCCESS) {
            return fail(INVALID_VALUE, diagnostics->message[0] ? diagnostics->message : "CANN model validation failed");
        }
    }
    if (api->registerRuntime() != MNN_CANN_STATUS_SUCCESS) {
        return fail(NO_EXECUTION, "CANN Runtime registration failed");
    }
    std::vector<ScheduleConfig> configs(1, schedule);
    const auto runtimes = Interpreter::createRuntime(configs);
    const auto found = runtimes.first.find(schedule.type);
    if (found == runtimes.first.end() || !found->second) {
        return fail(NO_EXECUTION, diagnostics->message[0] ? diagnostics->message : "CANN Runtime could not be created");
    }
    Session* session = interpreter->createMultiPathSession(configs, runtimes);
    if (session == nullptr)
        return fail(NO_EXECUTION, "CANN session scheduling failed");
    int resizeStatus = -1;
    const bool ready = interpreter->getSessionInfo(session, Interpreter::RESIZE_STATUS, &resizeStatus) &&
                       resizeStatus == 0 && diagnostics->code == NO_ERROR && diagnostics->readyCount > 0;
    if (!ready) {
        const ErrorCode code =
            diagnostics->code != NO_ERROR ? static_cast<ErrorCode>(diagnostics->code) : COMPUTE_SIZE_ERROR;
        const std::string message = diagnostics->message[0] ? diagnostics->message : "CANN initial resize failed";
        interpreter->releaseSession(session);
        return fail(code, message);
    }
    result.session = session;
    return result;
}
} // namespace MNN
#endif
