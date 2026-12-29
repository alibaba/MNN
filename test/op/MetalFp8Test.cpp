//
//  MetalFp8Test.cpp
//  MNNTests
//
//  Created by MNN on 2026/12/28.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "MetalFp8Reference.hpp"
#include "MNNTestSuite.h"

#include <cstdio>

namespace {

namespace Fp8 = MNN::MetalFp8;

struct TestState {
    std::size_t checks;
    std::size_t failures;

    TestState() : checks(0), failures(0) {}

    void expect(bool condition, const char* label, unsigned context = 0) {
        ++checks;
        if (!condition) {
            if (failures < 32) {
                std::fprintf(stderr, "FAIL: %s, context=0x%08x\n", label, context);
            }
            ++failures;
        }
    }

    void expectByte(uint8_t actual, uint8_t expected, const char* label, unsigned context) {
        ++checks;
        if (actual != expected) {
            if (failures < 32) {
                std::fprintf(stderr, "FAIL: %s, context=0x%08x, actual=0x%02x, expected=0x%02x\n", label, context,
                             static_cast<unsigned>(actual), static_cast<unsigned>(expected));
            }
            ++failures;
        }
    }
};

uint32_t floatBits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float floatFromBits(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

double oracleDecode(uint8_t bits) {
    const unsigned magnitude = bits % 128;
    const unsigned exponent = magnitude / 8;
    const unsigned mantissa = magnitude % 8;
    double value;
    if (magnitude == 127) {
        value = std::numeric_limits<double>::quiet_NaN();
    } else if (exponent == 0) {
        value = static_cast<double>(mantissa) / 512.0;
    } else {
        value = (1.0 + static_cast<double>(mantissa) / 8.0) * std::ldexp(1.0, static_cast<int>(exponent) - 7);
    }
    return bits >= 128 ? -value : value;
}

double oracleFp16(uint16_t bits) {
    const unsigned exponent = (bits / 1024) % 32;
    const unsigned mantissa = bits % 1024;
    double value;
    if (exponent == 31) {
        value = mantissa == 0 ? std::numeric_limits<double>::infinity() : std::numeric_limits<double>::quiet_NaN();
    } else if (exponent == 0) {
        value = static_cast<double>(mantissa) / 16777216.0;
    } else {
        value = (1.0 + static_cast<double>(mantissa) / 1024.0) * std::ldexp(1.0, static_cast<int>(exponent) - 15);
    }
    return bits >= 32768 ? -value : value;
}

uint8_t oracleEncode(double value) {
    if (std::isnan(value)) {
        return 0x7f;
    }
    const unsigned sign = std::signbit(value) ? 128 : 0;
    if (std::fabs(value) >= oracleDecode(126)) {
        return static_cast<uint8_t>(sign + 126);
    }
    unsigned best = sign;
    double bestDistance = std::numeric_limits<double>::infinity();
    for (unsigned bits = 0; bits < 256; ++bits) {
        if ((bits / 128) * 128 != sign || bits % 128 == 127) {
            continue;
        }
        const double distance = std::fabs(value - oracleDecode(static_cast<uint8_t>(bits)));
        if (distance < bestDistance || (distance == bestDistance && bits % 2 == 0 && best % 2 != 0)) {
            best = bits;
            bestDistance = distance;
        }
    }
    return static_cast<uint8_t>(best);
}

void testDecodeAndRoundTrip(TestState& test) {
    unsigned nanCount = 0;
    for (unsigned bits = 0; bits < 256; ++bits) {
        const uint8_t byte = static_cast<uint8_t>(bits);
        const float actual = Fp8::decode(byte);
        const double expected = oracleDecode(byte);
        if (std::isnan(expected)) {
            ++nanCount;
            test.expect(std::isnan(actual), "E4M3 NaN decode", bits);
            test.expect(std::signbit(actual) == (bits >= 128), "E4M3 NaN sign", bits);
            test.expectByte(Fp8::encode(actual), 0x7f, "canonical E4M3 NaN", bits);
        } else {
            test.expect(floatBits(actual) == floatBits(static_cast<float>(expected)), "E4M3 exact decode", bits);
            test.expectByte(Fp8::encode(actual), byte, "encode(decode(byte))", bits);
        }
    }
    test.expect(nanCount == 2, "exactly two E4M3 NaNs");
}

void testMidpoints(TestState& test) {
    const float infinity = std::numeric_limits<float>::infinity();
    for (unsigned lower = 0; lower < 126; ++lower) {
        const float midpoint = static_cast<float>(
            (oracleDecode(static_cast<uint8_t>(lower)) + oracleDecode(static_cast<uint8_t>(lower + 1))) / 2.0);
        const unsigned even = lower % 2 == 0 ? lower : lower + 1;
        for (unsigned sign = 0; sign <= 128; sign += 128) {
            const float direction = sign == 0 ? 1.0f : -1.0f;
            const unsigned context = sign + lower;
            test.expectByte(Fp8::encode(direction * midpoint), static_cast<uint8_t>(sign + even),
                            "RNE adjacent midpoint", context);
            test.expectByte(Fp8::encode(direction * std::nextafter(midpoint, 0.0f)), static_cast<uint8_t>(sign + lower),
                            "nextafter midpoint toward zero", context);
            test.expectByte(Fp8::encode(direction * std::nextafter(midpoint, infinity)),
                            static_cast<uint8_t>(sign + lower + 1), "nextafter midpoint away from zero", context);
        }
    }
}

void testSpecialValues(TestState& test) {
    const float infinity = std::numeric_limits<float>::infinity();
    const float values[] = {0.0f,
                            -0.0f,
                            448.0f,
                            -448.0f,
                            449.0f,
                            -449.0f,
                            464.0f,
                            -464.0f,
                            infinity,
                            -infinity,
                            std::nextafter(448.0f, 0.0f),
                            std::nextafter(-448.0f, 0.0f),
                            std::nextafter(448.0f, infinity),
                            std::nextafter(-448.0f, -infinity),
                            std::numeric_limits<float>::max(),
                            -std::numeric_limits<float>::max(),
                            std::numeric_limits<float>::min(),
                            -std::numeric_limits<float>::min(),
                            std::numeric_limits<float>::denorm_min(),
                            -std::numeric_limits<float>::denorm_min(),
                            std::ldexp(1.0f, -10),
                            -std::ldexp(1.0f, -10),
                            std::ldexp(1.0f, -9),
                            -std::ldexp(1.0f, -9),
                            std::ldexp(7.0f, -9),
                            -std::ldexp(7.0f, -9),
                            std::ldexp(1.0f, -6),
                            -std::ldexp(1.0f, -6)};
    for (std::size_t i = 0; i < sizeof(values) / sizeof(values[0]); ++i) {
        test.expectByte(Fp8::encode(values[i]), oracleEncode(values[i]), "special float encode", floatBits(values[i]));
    }
    test.expectByte(Fp8::encode(0.0f), 0x00, "positive zero", 0);
    test.expectByte(Fp8::encode(-0.0f), 0x80, "negative zero", 0x80000000u);
    test.expectByte(Fp8::encode(448.0f), 0x7e, "positive finite maximum", 0);
    test.expectByte(Fp8::encode(-448.0f), 0xfe, "negative finite maximum", 0);
    test.expectByte(Fp8::encode(infinity), 0x7e, "positive infinity saturates", 0);
    test.expectByte(Fp8::encode(-infinity), 0xfe, "negative infinity saturates", 0);
    const uint32_t nans[] = {0x7f800001u, 0x7fc00000u, 0x7fffffffu, 0xff800001u, 0xffc00000u, 0xffffffffu};
    for (std::size_t i = 0; i < sizeof(nans) / sizeof(nans[0]); ++i) {
        test.expectByte(Fp8::encode(floatFromBits(nans[i])), 0x7f, "canonical float NaN", nans[i]);
    }
}

void testAllFp16(TestState& test) {
    for (unsigned bits = 0; bits < 65536; ++bits) {
        const uint16_t input = static_cast<uint16_t>(bits);
        const double reference = oracleFp16(input);
        const float decoded = Fp8::decodeFp16(input);
        if (std::isnan(reference)) {
            test.expect(std::isnan(decoded), "FP16 NaN classification", bits);
            test.expect(std::signbit(decoded) == (bits >= 32768), "FP16 NaN sign", bits);
        } else {
            test.expect(floatBits(decoded) == floatBits(static_cast<float>(reference)), "FP16 exact conversion", bits);
        }
        test.expectByte(Fp8::encode(decoded), oracleEncode(reference), "FP16 encode versus exhaustive oracle", bits);
    }
}

} // namespace

class MetalFp8ReferenceTest : public MNNTestCase {
public:
    bool run(int precision) override {
        TestState test;
        testDecodeAndRoundTrip(test);
        testMidpoints(test);
        testSpecialValues(test);
        testAllFp16(test);
        if (test.failures != 0) {
            std::fprintf(stderr, "FAILED: %zu failures in %zu checks\n", test.failures, test.checks);
            return false;
        }
        std::printf("PASS: %zu checks; 256 E4M3 bytes and 65536 FP16 patterns.\n", test.checks);
        return true;
    }
};
MNNTestSuiteRegister(MetalFp8ReferenceTest, "metal/fp8/reference");
