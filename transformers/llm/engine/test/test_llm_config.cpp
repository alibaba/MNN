//
//  test_llm_config.cpp
//  MNN
//
//  Created by MNN on 2026/12/31.
//  Copyright © 2018, Alibaba Group Holding Limited
//
//  Unit tests for LlmConfig mllm backend config inheritance and override rules.
//

#include <cstdio>
#include <string>

#include "llmconfig.hpp"

// assert() is compiled out under NDEBUG and CI builds Release (-DCMAKE_BUILD_TYPE=Release
// implies -DNDEBUG), so a test written with assert() passes unconditionally there. These
// checks have to survive that: count the failures, report them, and exit non-zero.
static int gFailures = 0;
static int gChecks = 0;

#define CHECK_TRUE(...)                                             \
    do {                                                            \
        ++gChecks;                                                  \
        if (!(__VA_ARGS__)) {                                       \
            ++gFailures;                                            \
            printf("FAILED line %d: %s\n", __LINE__, #__VA_ARGS__); \
        }                                                           \
    } while (0)

using MNN::Transformer::LlmConfig;

static LlmConfig makeConfig(const std::string& jsonStr) {
    LlmConfig cfg;
    cfg.config_ = ujson::json::parse(jsonStr);
    cfg.mllm_config_ = cfg.config_.contains("mllm") ? cfg.config_["mllm"] : ujson::json();
    return cfg;
}

int main() {
    // 1. Partial mllm subobject overrides only specified keys and inherits the rest from top-level.
    {
        auto cfg = makeConfig(R"({
            "backend_type": "opencl",
            "thread_num": 8,
            "precision": "high",
            "power": "high",
            "memory": "high",
            "use_fp8_compute": true,
            "mllm": {
                "memory": "low"
            }
        })");
        CHECK_TRUE(cfg.backend_type(true) == "opencl");
        CHECK_TRUE(cfg.thread_num(true) == 8);
        CHECK_TRUE(cfg.precision(true) == "high");
        CHECK_TRUE(cfg.power(true) == "high");
        CHECK_TRUE(cfg.memory(true) == "low");
        CHECK_TRUE(cfg.use_fp8_compute(true) == true);

        // Top-level (mllm=false) remains unaffected by mllm override.
        CHECK_TRUE(cfg.backend_type(false) == "opencl");
        CHECK_TRUE(cfg.thread_num(false) == 8);
        CHECK_TRUE(cfg.precision(false) == "high");
        CHECK_TRUE(cfg.power(false) == "high");
        CHECK_TRUE(cfg.memory(false) == "high");
        CHECK_TRUE(cfg.use_fp8_compute(false) == true);
    }

    // 2. Explicit mllm values win over top-level for all six getters (both non-default and default values).
    {
        auto cfg = makeConfig(R"({
            "backend_type": "opencl",
            "thread_num": 8,
            "precision": "high",
            "power": "high",
            "memory": "high",
            "use_fp8_compute": false,
            "mllm": {
                "backend_type": "vulkan",
                "thread_num": 2,
                "precision": "normal",
                "power": "low",
                "memory": "normal",
                "use_fp8_compute": true
            }
        })");
        CHECK_TRUE(cfg.backend_type(true) == "vulkan");
        CHECK_TRUE(cfg.thread_num(true) == 2);
        CHECK_TRUE(cfg.precision(true) == "normal");
        CHECK_TRUE(cfg.power(true) == "low");
        CHECK_TRUE(cfg.memory(true) == "normal");
        CHECK_TRUE(cfg.use_fp8_compute(true) == true);

        CHECK_TRUE(cfg.backend_type(false) == "opencl");
        CHECK_TRUE(cfg.thread_num(false) == 8);
        CHECK_TRUE(cfg.precision(false) == "high");
        CHECK_TRUE(cfg.power(false) == "high");
        CHECK_TRUE(cfg.memory(false) == "high");
        CHECK_TRUE(cfg.use_fp8_compute(false) == false);

        // Explicit mllm values equal to hardcoded defaults still override top-level.
        auto cfgDefaults = makeConfig(R"({
            "backend_type": "opencl",
            "thread_num": 8,
            "precision": "high",
            "power": "high",
            "memory": "high",
            "use_fp8_compute": true,
            "mllm": {
                "backend_type": "cpu",
                "thread_num": 4,
                "precision": "low",
                "power": "normal",
                "memory": "low",
                "use_fp8_compute": false
            }
        })");
        CHECK_TRUE(cfgDefaults.backend_type(true) == "cpu");
        CHECK_TRUE(cfgDefaults.thread_num(true) == 4);
        CHECK_TRUE(cfgDefaults.precision(true) == "low");
        CHECK_TRUE(cfgDefaults.power(true) == "normal");
        CHECK_TRUE(cfgDefaults.memory(true) == "low");
        CHECK_TRUE(cfgDefaults.use_fp8_compute(true) == false);
    }

    // 3. No mllm subobject (mllm_config_ is null) or non-object mllm falls back to top-level safely.
    {
        auto cfg = makeConfig(R"({
            "backend_type": "metal",
            "thread_num": 6,
            "precision": "high",
            "power": "low",
            "memory": "high",
            "use_fp8_compute": true
        })");
        CHECK_TRUE(cfg.mllm_config_.is_null());
        CHECK_TRUE(cfg.backend_type(true) == "metal");
        CHECK_TRUE(cfg.thread_num(true) == 6);
        CHECK_TRUE(cfg.precision(true) == "high");
        CHECK_TRUE(cfg.power(true) == "low");
        CHECK_TRUE(cfg.memory(true) == "high");
        CHECK_TRUE(cfg.use_fp8_compute(true) == true);

        CHECK_TRUE(cfg.backend_type(false) == "metal");
        CHECK_TRUE(cfg.thread_num(false) == 6);
        CHECK_TRUE(cfg.precision(false) == "high");
        CHECK_TRUE(cfg.power(false) == "low");
        CHECK_TRUE(cfg.memory(false) == "high");
        CHECK_TRUE(cfg.use_fp8_compute(false) == true);

        auto cfgNullMllm = makeConfig(R"({
            "backend_type": "opencl",
            "thread_num": 8,
            "mllm": null
        })");
        CHECK_TRUE(cfgNullMllm.backend_type(true) == "opencl");
        CHECK_TRUE(cfgNullMllm.thread_num(true) == 8);

        auto cfgNonObjMllm = makeConfig(R"({
            "backend_type": "opencl",
            "thread_num": 8,
            "mllm": "invalid"
        })");
        CHECK_TRUE(cfgNonObjMllm.backend_type(true) == "opencl");
        CHECK_TRUE(cfgNonObjMllm.thread_num(true) == 8);
    }

    // 4. Empty config + empty mllm object returns hardcoded defaults.
    {
        auto cfg = makeConfig(R"({"mllm": {}})");
        CHECK_TRUE(cfg.backend_type(true) == "cpu");
        CHECK_TRUE(cfg.thread_num(true) == 4);
        CHECK_TRUE(cfg.precision(true) == "low");
        CHECK_TRUE(cfg.power(true) == "normal");
        CHECK_TRUE(cfg.memory(true) == "low");
        CHECK_TRUE(cfg.use_fp8_compute(true) == false);

        CHECK_TRUE(cfg.backend_type(false) == "cpu");
        CHECK_TRUE(cfg.thread_num(false) == 4);
        CHECK_TRUE(cfg.precision(false) == "low");
        CHECK_TRUE(cfg.power(false) == "normal");
        CHECK_TRUE(cfg.memory(false) == "low");
        CHECK_TRUE(cfg.use_fp8_compute(false) == false);

        // Completely empty config (mllm_config_ null) also returns hardcoded defaults.
        auto cfgEmpty = makeConfig(R"({})");
        CHECK_TRUE(cfgEmpty.backend_type(true) == "cpu");
        CHECK_TRUE(cfgEmpty.thread_num(true) == 4);
        CHECK_TRUE(cfgEmpty.precision(true) == "low");
        CHECK_TRUE(cfgEmpty.power(true) == "normal");
        CHECK_TRUE(cfgEmpty.memory(true) == "low");
        CHECK_TRUE(cfgEmpty.use_fp8_compute(true) == false);
    }

    // 5. Empty mllm object {} inherits all six getters from top-level.
    {
        auto cfg = makeConfig(R"({
            "backend_type": "opencl",
            "thread_num": 8,
            "precision": "high",
            "power": "high",
            "memory": "high",
            "use_fp8_compute": true,
            "mllm": {}
        })");
        CHECK_TRUE(cfg.backend_type(true) == "opencl");
        CHECK_TRUE(cfg.thread_num(true) == 8);
        CHECK_TRUE(cfg.precision(true) == "high");
        CHECK_TRUE(cfg.power(true) == "high");
        CHECK_TRUE(cfg.memory(true) == "high");
        CHECK_TRUE(cfg.use_fp8_compute(true) == true);
    }

    printf("test_llm_config: %d checks, %d failures\n", gChecks, gFailures);
    return gFailures == 0 ? 0 : 1;
}
