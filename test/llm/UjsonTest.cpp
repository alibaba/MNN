//
//  UjsonTest.cpp
//  MNNTests
//
//  Created by MNN on 2026/12/30.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "MNNTestSuite.h"
#include "ujson.hpp"

// Integer settings written as JSON floats, e.g. {"top_k": 20.0} from Python, read as integers.
class UjsonFloatToIntegerTest : public MNNTestCase {
    bool run(int precision) override {
        auto config = ujson::json::parse(R"({"top_k": 20.0, "max_new_tokens": 1e3, "chunk": 2.5, "n": -3.0})");
        MNNTEST_ASSERT(config.value("top_k", -1) == 20);
        MNNTEST_ASSERT(config.value("max_new_tokens", 512) == 1000);
        MNNTEST_ASSERT(config.value("chunk", 0) == 2);
        MNNTEST_ASSERT(config["n"].get<int64_t>() == -3);
        return true;
    }
};
MNNTestSuiteRegister(UjsonFloatToIntegerTest, "llm/ujson_float_to_integer");
