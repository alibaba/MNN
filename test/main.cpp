//
//  main.cpp
//  MNN
//
//  Created by MNN on 2018/07/19.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <MNN/MNNForwardType.h>
#include <MNN/expr/Executor.hpp>
#include <string.h>
#include "MNNTestSuite.h"
#include "TestUtils.h"
#include "core/Backend.hpp"

int main(int argc, char* argv[]) {
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        MNN_PRINT("./run_test.out [test_name] [backend] [precision] [thread/mode] [flag]\n");
        MNN_PRINT("\t backend: 0 - CPU (default), 1 - Metal, 3 - OpenCL\n");
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
        MNN_PRINT("\t Metal FP8 tests: ./run_test.out metal/fp8 1 2 1 (benchmarks: speed/metal/fp8)\n");
#endif
        MNN_PRINT("\t precision: 0 - Normal, 1 - High (default), 2 - Low\n");
        return 0;
    }
    int precision = (int)MNN::BackendConfig::Precision_High;
    int memory = (int)MNN::BackendConfig::Memory_Normal;
    int thread = 1;
    const char* flag = "";
    MNN::BackendConfig config;
    config.precision = (MNN::BackendConfig::PrecisionMode)precision;
    config.memory = (MNN::BackendConfig::MemoryMode)memory;
    auto type = MNN_FORWARD_CPU;
    if (argc > 2) {
        type = (MNNForwardType)atoi(argv[2]);
        FUNC_PRINT(type);
        if (argc > 3) {
            precision   = atoi(argv[3]);
        }
        if (argc > 4) {
            thread = atoi(argv[4]);
        }
        if (argc > 5) {
            flag = argv[5];
        }
        if (argc > 6) {
            memory = atoi(argv[6]);
        }
        FUNC_PRINT(thread);
        FUNC_PRINT(precision);
        if (precision > MNN::BackendConfig::Precision_Low_BF16) {
            MNN_ERROR("Invalid precision mode, use 0 instead\n");
            precision = 0;
        }
        FUNC_PRINT(memory);
        if (memory > MNN::BackendConfig::Memory_Low) {
            MNN_ERROR("Invalid memory mode, use 0 instead\n");
            memory = 0;
        }
        config.precision = (MNN::BackendConfig::PrecisionMode)precision;
        config.memory = (MNN::BackendConfig::MemoryMode)memory;
    }
    int dynamicOption = 0;
    if (argc > 7) {
        dynamicOption = atoi(argv[7]);
        FUNC_PRINT(dynamicOption);
    }
    bool enableKleidiAI = false;
    if (argc > 8) {
        enableKleidiAI = atoi(argv[8]) > 0 ? true : false;
        FUNC_PRINT(enableKleidiAI);
    }
    int divisionRatio = 1;
    if (argc > 9) {
        divisionRatio = atoi(argv[9]);
        FUNC_PRINT(divisionRatio);
    }
    auto exe = MNN::Express::Executor::newExecutor(type, config, thread);
    if (exe == nullptr) {
        MNN_ERROR("Can't create executor with type:%d, exit!\n", type);
        return 0;
    }
    MNN::Express::ExecutorScope scope(exe);
    exe->setGlobalExecutorConfig(type, config, thread);
    // set hint
    MNN::RuntimeHint hint;
    hint.dynamicQuantOption = dynamicOption;
    hint.enableKleidiAI = enableKleidiAI;
    hint.divisionRatio = divisionRatio;
    scope.Current()->getRuntime().second->setRuntimeHint(hint);
    MNNTestSuite::get()->pStaus.memory = memory;
    MNNTestSuite::get()->pStaus.precision = precision;
    MNNTestSuite::get()->pStaus.forwardType = type;
    MNNTestSuite::get()->pStaus.dynamicOption = dynamicOption;
    MNNTestSuite::get()->pStaus.thread = argc > 4 ? thread : 0;
    // Tests use FP16 inputs and tolerances for Metal Normal. The executor and
    // pStaus retain the requested mode for tests that need the original config.
    const int testPrecision = type == MNN_FORWARD_METAL && precision == MNN::BackendConfig::Precision_Normal
                                  ? MNN::BackendConfig::Precision_Low : precision;
    if (argc > 1 && strcmp(argv[1], "all") != 0) {
        return MNNTestSuite::run(argv[1], testPrecision, flag);
    }
    return MNNTestSuite::runAll(testPrecision, flag);
}
