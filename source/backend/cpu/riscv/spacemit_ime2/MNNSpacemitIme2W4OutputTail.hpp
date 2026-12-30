//
//  MNNSpacemitIme2W4OutputTail.hpp
//  MNN
//
//  Created by MNN on 2026/12/29.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MNN_SPACEMIT_IME2_W4_OUTPUT_TAIL_HPP
#define MNN_SPACEMIT_IME2_W4_OUTPUT_TAIL_HPP

#include <cstddef>
#include <cstdint>

struct QuanPostTreatParameters;

size_t MNNSpacemitIme2LinearTailWorkspaceBytes(size_t depthQuads, size_t groups, size_t blocks, size_t rows, int threads);
extern "C" int MNNSpacemitIme2LinearTailGemmC4(int8_t* dst, const int8_t* input, const int8_t* weight,
                                              size_t depthQuads, size_t dstStep, size_t groups,
                                              const QuanPostTreatParameters* post, size_t rows, int threads,
                                              void* context, uint8_t* workspace, size_t workspaceBytes);

#endif
