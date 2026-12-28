#include "backend/CannBackendConfig.hpp"
#include "include/MNNCannBackend.h"
#include "MNN_generated.h"
#include <limits>

namespace MNN {
namespace CANN {
bool registerCANNRuntimeCreator(bool explicitPlugin);
} // namespace CANN
} // namespace MNN

extern "C" MNNCannStatus MNNRegisterCANNRuntime(void) {
    return MNN::CANN::registerCANNRuntimeCreator(true) ? MNN_CANN_STATUS_SUCCESS : MNN_CANN_STATUS_UNAVAILABLE;
}

namespace {
MNNCannStatus validateModel(const MNNCannBackendConfigV1* config, const void* data, size_t size) {
    const auto status = MNN::validateCannConfig(config);
    if (status != MNN_CANN_STATUS_SUCCESS)
        return status;
    const auto fail = [config](const char* message) {
        MNN::cannDiagnostic(config->diagnostics, MNN_CANN_STAGE_CONFIG, MNN::INVALID_VALUE, message);
        return MNN_CANN_STATUS_INVALID_ARGUMENT;
    };
    if (data == nullptr || size < sizeof(uint32_t) ||
        size >= static_cast<size_t>(std::numeric_limits<flatbuffers::soffset_t>::max())) {
        return fail("Invalid CANN model buffer size");
    }
    flatbuffers::Verifier verifier(static_cast<const uint8_t*>(data), size);
    if (!MNN::VerifyNetBuffer(verifier))
        return fail("Invalid CANN model FlatBuffer");
    const auto* net = MNN::GetNet(data);
    return net->oplists() != nullptr && net->oplists()->size() != 0 ? MNN_CANN_STATUS_SUCCESS
                                                                    : fail("CANN model has no operators");
}
} // namespace

extern "C" const MNNCannBackendApiV1* MNNGetCannBackendApiV1(void) {
    static const MNNCannBackendApiV1 api = {
        sizeof(MNNCannBackendApiV1),
        MNN_CANN_PLUGIN_ABI_VERSION,
        MNN_FORWARD_CANN,
        MNNRegisterCANNRuntime,
        validateModel,
    };
    return &api;
}
