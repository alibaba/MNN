//
//  TestUtils.h
//  MNN
//
//  Created by MNN on 2019/01/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef TestUtils_h
#define TestUtils_h

#include <assert.h>
#include <cmath>
#include <stdio.h>
#include <functional>
#include <string>
#include <MNN/MNNForwardType.h>
#include <MNN/Tensor.hpp>
#include <math.h>
#include <iostream>
#include "core/Backend.hpp"
#include <MNN/expr/Executor.hpp>
#include <MNN/expr/ExecutorScope.hpp>
#include "MNN_generated.h"
/**
 * @brief dispatch payload on all available backends
 * @param payload   test to perform
 */
void dispatch(std::function<void(MNNForwardType)> payload);
/**
 * @brief dispatch payload on given backend
 * @param payload   test to perform
 * @param backend   given backend
 */
void dispatch(std::function<void(MNNForwardType)> payload, MNNForwardType backend);

template <typename T>
bool checkScalarWithTolerance(T result, T reference, double threshold) {
    // Equal infinities match, but NaNs and other non-finite mismatches do not.
    return result == reference ||
           (std::isfinite(result) && std::isfinite(reference) && fabs(result - reference) <= threshold);
}

/**
 @brief check the result with the ground truth
 @param result data
 @param rightData
 @param size
 @param threshold
 */
template <typename T>
bool checkVector(const T* result, const T* rightData, size_t size, T threshold){
    // MNN_ASSERT is a no-op in release builds; a null result means the backend refused the
    // readback (error state), which must fail the case instead of dereferencing null.
    if (nullptr == result || nullptr == rightData) {
        MNN_ERROR("checkVector: null data (result=%p, rightData=%p), backend readback likely failed\n", result,
                  rightData);
        return false;
    }
    for(int i = 0; i < size; ++i){
        if (!checkScalarWithTolerance(result[i], rightData[i], threshold)) {
            std::cout << "No." << i << " error, right: " << rightData[i] << ", compute: " << result[i] << std::endl;
            return false;
        }
    }
    return true;
}

template <typename T>
bool checkVectorByRelativeError(const T* result, const T* rightData, int size, float rtol) {
    if (nullptr == result || nullptr == rightData) {
        MNN_ERROR("checkVectorByRelativeError: null data (result=%p, rightData=%p), backend readback likely failed\n",
                  result, rightData);
        return false;
    }

    float maxValue = 0.0f;
    for(int i = 0; i < size; ++i){
        if (std::isfinite(rightData[i])) {
            maxValue = fmax(fabs(rightData[i]), maxValue);
        }
    }
    float reltiveError = maxValue * rtol;
    for(int i = 0; i < size; ++i){
        if (!checkScalarWithTolerance(result[i], rightData[i], reltiveError)) {
            std::cout << i << ": right: " << rightData[i] << ", compute: " << result[i] << std::endl;
            return false;
        }
    }
    return true;
}

template <typename T>
bool checkVectorByRelativeError(const T* result, const T* rightData, const T* alterRightData, int size, float rtol) {
    if (nullptr == result || nullptr == rightData || nullptr == alterRightData) {
        MNN_ERROR("checkVectorByRelativeError: null data (result=%p, rightData=%p, alter=%p), readback likely failed\n",
                  result, rightData, alterRightData);
        return false;
    }

    float maxValue = 0.0f;
    for(int i = 0; i < size; ++i) {
        if (std::isfinite(rightData[i])) {
            maxValue = fmax(fabs(rightData[i]), maxValue);
        }
        if (std::isfinite(alterRightData[i])) {
            maxValue = fmax(fabs(alterRightData[i]), maxValue);
        }
    }
    float reltiveError = maxValue * rtol;
    for(int i = 0; i < size; ++i) {
        if (!checkScalarWithTolerance(result[i], rightData[i], reltiveError) &&
            !checkScalarWithTolerance(result[i], alterRightData[i], reltiveError)) {
            std::cout << i << ": right: " << rightData[i] << " or " << alterRightData[i] << ", compute: " << result[i] << std::endl;
            std::cout << "abs error is " << fabs(result[i] - rightData[i]) << ", but relative error is required: " << reltiveError << std::endl;
            return false;
        }
    }
    return true;
}

int getTestPrecision(MNNForwardType forwardType, MNN::BackendConfig::PrecisionMode precision, bool isSupportFp16);

float convertFP32ToBF16(float fp32Value);
float convertFP32ToFP16(float fp32Value);

inline float keepFP32Precision(float fp32Value) {
    return fp32Value;
}
MNNForwardType getCurrentType();

std::shared_ptr<MNN::Express::Executor> cloneCurrentExecutor();

using ConvertFP32 = float(*)(float fp32Value);

const static std::vector<ConvertFP32> FP32Converter = {
    keepFP32Precision,
    keepFP32Precision,
#ifdef MNN_SUPPORT_BF16
    convertFP32ToBF16,
#else
    keepFP32Precision,
#endif
    convertFP32ToFP16
};

#endif /* TestUtils_h */
