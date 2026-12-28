#pragma once

#include <string>

namespace MNN {
namespace pymnn {

enum VendorBackendId : int {
    VENDOR_BACKEND_QNN = 0,
    VENDOR_BACKEND_NEUROPILOT = 1,
    VENDOR_BACKEND_HIAI = 2,
    VENDOR_BACKEND_HEXAGON = 3,
};

struct VendorBackendLoadResult {
    bool success = false;
    int forwardType = 0;
    std::string failedLibrary;
    std::string message;
};

#if defined(PYMNN_ANDROID_REMOTE_LOADER)
VendorBackendLoadResult loadVendorBackend(int backendId);
#else
inline VendorBackendLoadResult loadVendorBackend(int) {
    VendorBackendLoadResult result;
    result.success = false;
    result.forwardType = 0;
    result.message = "vendor remote loader is only supported on Android";
    return result;
}
#endif

} // namespace pymnn
} // namespace MNN
