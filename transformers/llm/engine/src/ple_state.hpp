//
//  ple_state.hpp
//  MNN
//
//  Created by MNN on 2026/12/25.
//  Copyright © 2026, Alibaba Group Holding Limited
//

#ifndef MNN_LLM_PLE_STATE_HPP
#define MNN_LLM_PLE_STATE_HPP

#include <MNN/expr/Expr.hpp>
#include <vector>

namespace MNN {
namespace Transformer {

// Pending n-gram inputs and the rewind window for a single PLE convolution.
struct PleState {
    std::vector<int> pending;
    size_t consumed = 0;
    const float* next = nullptr;
    float* destination = nullptr;

    // Keep at most one extra window of frames evicted from the convolution.
    // A step longer than the window hides intermediate frames from the runtime.
    std::vector<float> evicted;
    size_t cursor = 0, available = 0;
    bool trackWindow = false;

    void remember(const Express::VARP& conv, size_t length);
    bool rewind(const Express::VARP& conv, size_t count);
};

} // namespace Transformer
} // namespace MNN
#endif
