#include "graph_types.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        std::exit(2);
    }
}
template <class T>
static T* upload(const std::vector<T>& data) {
    T* dst;
    check(cudaMalloc(&dst, data.size() * sizeof(T)));
    check(cudaMemcpy(dst, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dst;
}
// Retain the immutable weights for the lifetime of the benchmark cache.
static void trial(int m, int n, int k, bool gated, std::vector<void*>& weights, int count = 1) {
    unsigned state = 12345;
    auto next = [&]() {
        state = 1664525u * state + 1013904223u;
        return state >> 16;
    };
    std::vector<half> input(size_t(m) * k), bias(n);
    for (size_t i = 0; i < input.size(); ++i) {
        float v = (int(next() % 257) - 128) / 64.f;
        input[i] = half(i % 17 == 0 ? -0.f : i % 31 == 0 ? 0x1p-20f : v);
    }
    for (auto& v : bias)
        v = half((int(next() % 31) - 15) / 128.f);
    auto dx = upload(input);
    PpBank banks[4]{};
    if (gated)
        count = 2;
    for (int i = 0; i < count; ++i) {
        const int cols = gated ? n : n + 8 * i;
        half* out = gated && i ? banks[0].dst : nullptr;
        if (!out)
            check(cudaMalloc(&out, size_t(m) * cols * sizeof(half)));
        std::vector<unsigned char> w(size_t(cols) * k / 2);
        std::vector<half> scale(size_t(cols) * (k / 64)), offset(scale.size());
        for (auto& v : w)
            v = next() & 255;
        for (auto& v : scale)
            v = half((1 + next() % 19) / 2048.f);
        for (auto& v : offset)
            v = half((int(next() % 17) - 8) / 1024.f);
        while (int(bias.size()) < cols)
            bias.push_back(half((int(next() % 31) - 15) / 128.f));
        banks[i] = {upload(w), upload(scale), upload(offset), upload(bias), out, cols};
        weights.push_back(const_cast<unsigned char*>(banks[i].w));
    }
    const int runs = gated || m == 1 ? 1 : 2;
    for (int run = 0; run < runs; ++run) {
        if (ppW4Graph(dx, m, k, banks, count, gated) != 1)
            std::abort();
    }
    check(cudaDeviceSynchronize());
    for (int i = 0; i < count; ++i) {
        if (!gated || i == 0)
            check(cudaFree(banks[i].dst));
        check(cudaFree((void*)banks[i].scale));
        check(cudaFree((void*)banks[i].offset));
        check(cudaFree((void*)banks[i].bias));
    }
    check(cudaFree(dx));
}
int main() {
    std::vector<void*> weights;
    unsetenv("PP_REFERENCE");
    setenv("PP_AUDIT", "1", 1);
    trial(3, 64, 64, true, weights);
    trial(17, 192, 320, true, weights);
    trial(33, 128, 512, true, weights);
    trial(129, 192, 1088, true, weights);
    trial(1, 192, 64, true, weights);
    trial(1, 64, 24704, true, weights);
    trial(1, 11008, 320, false, weights);
    trial(1, 11008, 49216, false, weights);
    trial(1, 192, 320, false, weights);
    trial(512, 128, 256, false, weights);
    trial(33, 72, 320, false, weights);
    trial(512, 64, 256, false, weights, 2);
    trial(1, 64, 320, false, weights, 3);
    trial(129, 120, 320, false, weights, 4);
    for (auto w : weights)
        check(cudaFree(w));
    return 0;
}
