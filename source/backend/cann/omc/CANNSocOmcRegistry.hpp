//
//  CANNSocOmcRegistry.hpp
//  MNN
//
//  Created by MNN on 2026/12/16.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MNN_CANN_SOC_OMC_REGISTRY_HPP
#define MNN_CANN_SOC_OMC_REGISTRY_HPP

#include <cstddef>
#include <cstdint>

namespace MNN {
namespace CANN {

struct CannOmcBlobView {
    const uint8_t* data;
    size_t size;
    size_t rawSize; // == size when uncompressed; > 0 original byte length when zlib-compressed
    bool isZlibCompressed;
};

struct CannSocVmBundle {
    const char* socId;         // Canonical SoC identifier (e.g. "kirin9030", "kirin9020", "kirinx90")
    const char* archTag;       // DaVinci AI Core ISA tag (e.g. "dav-l311", "dav-l310", "dav-l300")
    const char* matchKeywords; // Lowercase comma-separated hints matched against OS board/SoC properties
    CannOmcBlobView prefill;
    CannOmcBlobView decode;
    CannOmcBlobView moe;
};

extern const CannSocVmBundle* const kCannSocBundles;
extern const size_t kCannNumSocBundles;

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_SOC_OMC_REGISTRY_HPP
