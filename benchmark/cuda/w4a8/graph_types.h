#pragma once
#include <cuda_fp16.h>
struct PpBank {
    const unsigned char* w;
    const half* scale;
    const half* offset;
    const half* bias;
    half* dst;
    int cols;
};
extern "C" int ppW4Graph(const half* input, int rows, int depth, const PpBank* banks, int count, bool gated);
