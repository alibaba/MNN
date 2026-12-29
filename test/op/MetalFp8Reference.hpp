//
//  MetalFp8Reference.hpp
//  MNNTests
//
//  Created by MNN on 2026/12/28.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MNN_TEST_METAL_FP8_REFERENCE_HPP
#define MNN_TEST_METAL_FP8_REFERENCE_HPP

#include <Availability.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && \
    ((defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000) || \
     (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 270000))
#define MNN_TEST_METAL_FP8_SDK_AVAILABLE 1
#endif

namespace MNN {
namespace MetalFp8 {

bool deviceSupported();

inline float decode(uint8_t bits) {
    const unsigned magnitude = bits & 0x7f;
    const unsigned exponent = magnitude >> 3;
    const unsigned mantissa = magnitude & 7;
    float value;
    if (magnitude == 0x7f) {
        value = std::numeric_limits<float>::quiet_NaN();
    } else if (exponent == 0) {
        value = std::ldexp(static_cast<float>(mantissa), -9);
    } else {
        value = std::ldexp(static_cast<float>(8 + mantissa), static_cast<int>(exponent) - 10);
    }
    return (bits & 0x80) ? -value : value;
}

inline uint8_t encode(float value) {
    if (std::isnan(value)) {
        return 0x7f;
    }
    const uint8_t sign = std::signbit(value) ? 0x80 : 0;
    const float magnitude = std::fabs(value);
    if (magnitude >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7e);
    }
    unsigned low = 0;
    unsigned high = 0x7e;
    while (low < high) {
        const unsigned middle = low + (high - low) / 2;
        if (decode(static_cast<uint8_t>(middle)) < magnitude) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    if (low == 0 || decode(static_cast<uint8_t>(low)) == magnitude) {
        return static_cast<uint8_t>(sign | low);
    }
    const unsigned lower = low - 1;
    const double lowerDistance = static_cast<double>(magnitude) - decode(static_cast<uint8_t>(lower));
    const double upperDistance = static_cast<double>(decode(static_cast<uint8_t>(low))) - magnitude;
    if (lowerDistance < upperDistance || (lowerDistance == upperDistance && (lower & 1) == 0)) {
        low = lower;
    }
    return static_cast<uint8_t>(sign | low);
}

inline float decodeFp16(uint16_t bits) {
    static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559 &&
                      std::numeric_limits<float>::digits == 24,
                  "MetalFp8 requires IEEE-754 binary32 float");
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000) << 16;
    const unsigned exponent = (bits >> 10) & 31;
    uint32_t mantissa = bits & 0x03ff;
    uint32_t result = sign;
    if (exponent == 0) {
        if (mantissa != 0) {
            int normalizedExponent = -14;
            while ((mantissa & 0x0400) == 0) {
                mantissa <<= 1;
                --normalizedExponent;
            }
            result |= static_cast<uint32_t>(normalizedExponent + 127) << 23;
            result |= (mantissa & 0x03ff) << 13;
        }
    } else if (exponent == 31) {
        result |= 0x7f800000u | (mantissa << 13);
        if (mantissa != 0) {
            result |= 0x00400000u;
        }
    } else {
        result |= static_cast<uint32_t>(exponent + 112) << 23;
        result |= mantissa << 13;
    }
    float value;
    std::memcpy(&value, &result, sizeof(value));
    return value;
}

} // namespace MetalFp8
} // namespace MNN

#endif
