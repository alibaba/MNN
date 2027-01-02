//
//  ConfigPathTest.cpp
//  MNNTests
//  Created by MNN on 2027/01/02.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "MNNTestSuite.h"
#include "llmconfig.hpp"

using MNN::Transformer::LlmConfig;
using MNN::Transformer::LlmResources;

class LlmConfigPathTest : public MNNTestCase {
    bool run(int precision) override {
        LlmConfig config;
        config.base_dir_ = "/models/base/";
        config.config_ = ujson::json::parse(R"({
            "llm_model": "/models/shared/graph.mnn",
            "llm_weight": "/models/shared/weights.bin",
            "tokenizer_file": "tokenizer.txt",
            "embedding_file": "/models/shared/embedding.bin",
            "block_model": "/models/shared/block_",
            "talker_weight": "/models/shared/talker.weight",
            "lookup_file": "/models/shared/lookup.txt",
            "draft_model": "draft.mnn"
        })");
        MNNTEST_ASSERT(config.llm_model() == "/models/shared/graph.mnn");
        MNNTEST_ASSERT(config.llm_weight() == "/models/shared/weights.bin");
        MNNTEST_ASSERT(config.tokenizer_file() == "/models/base/tokenizer.txt");
        MNNTEST_ASSERT(config.embedding_file() == "/models/shared/embedding.bin");
        MNNTEST_ASSERT(config.block_model(2) == "/models/shared/block_2.mnn");
        MNNTEST_ASSERT(config.talker_weight() == "/models/shared/talker.weight");
        MNNTEST_ASSERT(config.lookup_file() == "/models/shared/lookup.txt");
        MNNTEST_ASSERT(config.draft_model() == "/models/base/draft.mnn");
        MNNTEST_ASSERT(config.llm_config() == "/models/base/llm_config.json");
        MNNTEST_ASSERT(config.npu_model_dir() == "/models/base/");
        MNNTEST_ASSERT(config.modelFile("/models/shared/quant.bin") == "/models/shared/quant.bin");
        config.config_["tokenizer_file"] = "/models/shared/tokenizer.txt";
        config.config_["llm_config"] = "/models/shared/llm_config.json";
        MNNTEST_ASSERT(config.tokenizer_file() == "/models/shared/tokenizer.txt");
        MNNTEST_ASSERT(config.llm_config() == "/models/shared/llm_config.json");
#ifdef _WIN32
        config.config_["llm_weight"] = "C:\\models\\weights.bin";
        MNNTEST_ASSERT(config.llm_weight() == "C:\\models\\weights.bin");
#endif
        return true;
    }
};
MNNTestSuiteRegister(LlmConfigPathTest, "llm/config_file_paths");

namespace {
class PackageResources : public LlmResources {
public:
    Resource resource(const std::string& path) const override {
        Resource result;
        if (path == "model/weights.bin") {
            static const uint8_t bytes[] = {1, 2, 3};
            result.data = bytes;
            result.size = sizeof(bytes);
        }
        return result;
    }
};
} // namespace

class LlmConfigPackagePathTest : public MNNTestCase {
    bool run(int precision) override {
        LlmConfig config;
        config.resources_ = std::make_shared<PackageResources>();
        config.base_dir_ = "model/";
        config.config_ = ujson::json::parse(R"({"llm_weight":"weights.bin"})");
        MNNTEST_ASSERT(config.llm_weight() == "model/weights.bin");
        const auto weights = config.resource(config.llm_weight());
        MNNTEST_ASSERT(weights.data != nullptr && weights.size == 3);
        MNNTEST_ASSERT(config.tokenizer_file() == "model/tokenizer.txt");
        MNNTEST_ASSERT(config.npu_model_dir() == "model/");
        return true;
    }
};
MNNTestSuiteRegister(LlmConfigPackagePathTest, "llm/config_package_paths");
