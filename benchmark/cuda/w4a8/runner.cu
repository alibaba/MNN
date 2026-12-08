#include "HalfMath.cuh"
#include "GemmW4A8.cuh"
#include "GroupW4.cuh"
#include "Gate.cuh"
#include "Head.cuh"
#include "graph_types.h"
#include "Pipeline.cuh"
#include "PackRow.cuh"
#include "NativeGate.cuh"
#include "NativeRow.cuh"
#include <cstdio>
#include <cstdlib>
#include <array>
#include <map>
#include "audit.cuh"
namespace O = MNN::CUDA::ExperimentalW4A8;
#define CK(e)                                                                  \
    do {                                                                       \
        auto rc = (e);                                                         \
        if (rc != cudaSuccess) {                                               \
            fprintf(stderr, "ppw4 %d %s\n", __LINE__, cudaGetErrorString(rc)); \
            abort();                                                           \
        }                                                                      \
    } while (0)
template <class T>
T* alloc(size_t n) {
    T* p;
    CK(cudaMalloc(&p, sizeof(T) * n));
    return p;
}
// One model with immutable weights on one device and default stream per benchmark process.
struct Cache {
    using Key = std::array<uintptr_t, 4>;
    struct Block {
        char* data;
        bool prepare;
    };
    std::map<Key, char*> resident[2];
    size_t used = 0, budget = 0, scratchCapacity = 0;
    char* scratch = nullptr;
    bool configured = false;
    Block block(int layout, const Key& key, size_t bytes) {
        if (!configured) {
            size_t freeBytes, total;
            CK(cudaMemGetInfo(&freeBytes, &total));
            constexpr size_t GiB = size_t(1) << 30;
            const char* forced = getenv("PP_CACHE_MIB");
            budget = forced ? size_t(strtoull(forced, nullptr, 10)) * (1 << 20)
                            : (freeBytes > 2 * GiB ? (freeBytes - 2 * GiB) / GiB * GiB : 0);
            fprintf(stderr, "PACK_BUDGET available_MiB=%zu budget_MiB=%zu\n", freeBytes >> 20, budget >> 20);
            configured = true;
        }
        auto& map = resident[layout];
        auto it = map.find(key);
        if (it != map.end())
            return {it->second, false};
        if (bytes <= budget - used) {
            char* data = alloc<char>(bytes);
            map.emplace(key, data);
            used += bytes;
            return {data, true};
        }
        if (bytes > scratchCapacity) {
            CK(cudaFree(scratch));
            scratch = alloc<char>(bytes);
            scratchCapacity = bytes;
        }
        return {scratch, true};
    }
    int sm = 0, sms = 0;
    O::HeadX* headX = nullptr;
    size_t headCapacity = 0;
    O::Activations x{};
    size_t capacity = 0;
    ~Cache() {
        for (auto& map : resident)
            for (auto& item : map)
                cudaFree(item.second);
        cudaFree(scratch);
        cudaFree(headX);
        cudaFree(x.values);
        cudaFree(x.affine);
    }
};
__global__ void compareW4(const half* out, const half* gate, const float* raw, const half* bias, int n, int count,
                          unsigned* bad) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        half expected = gate ? gate[i] : half(raw[i] + float(bias[i % n]));
        if (!isfinite(float(out[i])) || __half_as_ushort(out[i]) != __half_as_ushort(expected))
            atomicAdd(bad, 1u);
    }
}
__global__ void roundedOutput(const float* raw, const half* bias, half* dst, size_t ne, int n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < ne; i += size_t(blockDim.x) * gridDim.x)
        dst[i] = half(raw[i] + float(bias[i % n]));
}
static void referenceGroup(const half* input, int m, int k, const PpBank* b, int count, bool gated) {
    auto x = alloc<half>(size_t(m) * k);
    CK(cudaMemcpy(x, input, size_t(m) * k * sizeof(half), cudaMemcpyDeviceToDevice));
    auto bank = [](const PpBank& a) { return AuditBank{a.w, a.scale, a.offset, a.bias}; };
    for (int j = 0; j < (gated ? 1 : count); ++j) {
        auto ne = size_t(m) * b[j].cols;
        auto y = gated ? b[j].dst : alloc<half>(ne);
        auto raw = gated ? nullptr : alloc<float>(ne);
        CK(runAuditGate(x, bank(b[j]), bank(b[gated ? 1 : j]), y, m, b[j].cols, k, 64, raw, nullptr));
        if (!gated) {
            roundedOutput<<<512, 256>>>(raw, b[j].bias, b[j].dst, ne, b[j].cols);
            CK(cudaGetLastError());
            CK(cudaFree(raw));
            CK(cudaFree(y));
        }
    }
    CK(cudaFree(x));
}
static size_t align256(size_t n) {
    return (n + 255) & ~size_t(255);
}
extern "C" int ppW4Graph(const half* input, int m, int k, const PpBank* banks, int count, bool gated) {
    if (!input || !banks || (reinterpret_cast<uintptr_t>(input) & 7) || count < 1 || count > 4 || (gated && count != 2))
        return 0;
    static Cache c;
    if (!c.sms) {
        int device;
        CK(cudaGetDevice(&device));
        int major, minor;
        CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        c.sm = 10 * major + minor;
        CK(cudaDeviceGetAttribute(&c.sms, cudaDevAttrMultiProcessorCount, device));
    }
    O::Members p{};
    Cache::Key key{};
    int totalTiles = 0;
    int end = 0;
    bool tail = (m % 128) != 0;
    for (int j = 0; j < count; j++) {
        auto& b = banks[j];
        int n = b.cols;
        if (!O::supported(c.sm, m, n, k) || n % 8 || !b.w || !b.scale || !b.offset || !b.bias || !b.dst ||
            (reinterpret_cast<uintptr_t>(b.w) & 15) ||
            ((reinterpret_cast<uintptr_t>(b.bias) | reinterpret_cast<uintptr_t>(b.dst)) & 3) ||
            (gated && (n % 64 || n != banks[0].cols)))
            return 0;
        key[j] = reinterpret_cast<uintptr_t>(b.w);
        totalTiles += O::tiles(n, 64);
    }
    if (count > 1 && !gated && totalTiles > 65535)
        return 0;
    if (getenv("PP_REFERENCE")) {
        referenceGroup(input, m, k, banks, count, gated);
        return 1;
    }
    const bool rowVector = (m == 1 && banks[0].cols % 32 == 0 && (count == 1 || gated));
    const bool small = rowVector && (gated || O::tiles(banks[0].cols, 64) < 2 * c.sms);
    const bool head = rowVector && !small;
    const bool native = gated || head;
    const int sets = native ? 0 : count;
    size_t offsets[4]{}, meta[4]{}, bytes = 0;
    for (int j = 0; j < sets; j++) {
        const int n = banks[j].cols;
        size_t values, scales;
        if (small) {
            values = size_t(n) * k / 2;
            scales = size_t(n) * (k / 64) * sizeof(half2);
        } else {
            values = O::weightWords(n, k) * sizeof(uint32_t);
            scales = O::weightScales(n, k) * sizeof(float2);
        }
        offsets[j] = bytes;
        meta[j] = bytes + align256(values);
        bytes = meta[j] + align256(scales);
    }
    auto block = native ? Cache::Block{nullptr, false} : c.block(small ? 1 : 0, key, bytes);
    for (int j = 0; j < count; j++) {
        auto& b = banks[j];
        int n = b.cols;
        p.out[j] = b.dst;
        p.b[j] = b.bias;
        p.n[j] = n;
        if (rowVector || native)
            continue;
        O::Weights w{reinterpret_cast<uint32_t*>(block.data + offsets[j]),
                     reinterpret_cast<float2*>(block.data + meta[j])};
        if (block.prepare)
            CK(O::pack(b.w, b.scale, b.offset, w, n, k));
        p.w[j] = w;
        p.end[j] = (end += O::tiles(n, 64));
        tail |= n % 64 != 0;
    }
    size_t need = O::activationFragments(m, k);
    if (!rowVector && need > c.capacity) {
        CK(cudaFree(c.x.values));
        CK(cudaFree(c.x.affine));
        c.x = {alloc<uint4>(need), alloc<float4>(O::activationScales(m, k))};
        c.capacity = need;
    }
    bool audit = getenv("PP_AUDIT") != nullptr;
    half* snapshot = nullptr;
    if (audit) {
        snapshot = alloc<half>(size_t(m) * k);
        CK(cudaMemcpy(snapshot, input, size_t(m) * k * 2, cudaMemcpyDeviceToDevice));
    }
    if (!rowVector && native) {
        const dim3 grid(O::tiles(m, 128) * 8, O::tiles(k / 32, 4));
        if (m % 128)
            O::nativePackX<true><<<grid, 128>>>(input, c.x, m, k);
        else
            O::nativePackX<false><<<grid, 128>>>(input, c.x, m, k);
        CK(cudaGetLastError());
    } else if (!rowVector)
        CK(O::quantize(input, c.x, m, k));
    else {
        if (size_t(k / 32) > c.headCapacity) {
            CK(cudaFree(c.headX));
            c.headX = alloc<O::HeadX>(k / 32);
            c.headCapacity = k / 32;
        }
        if (native)
            O::nativeRowX<<<O::tiles(k, 128), 128>>>(input, c.headX, k / 32);
        else
            O::packRowX<<<O::tiles(k, 128), 128>>>(input, c.headX, k / 32);
    }
    if (native && rowVector) {
        int n = p.n[0], ng = k / 32;
        const auto& a = banks[0];
        const auto& b = banks[gated ? 1 : 0];
        const size_t shared = size_t(ng) * 2 * (gated ? 2 : 1) * sizeof(float4);
        if (shared <= 48 * 1024) {
            if (gated)
                O::nativeTile<2, 4, true><<<O::tiles(n, 2), 128, shared>>>(a, b, c.headX, n, ng);
            else
                O::nativeTile<2, 4, false><<<O::tiles(n, 2), 128, shared>>>(a, b, c.headX, n, ng);
        } else {
            if (gated)
                O::nativeSerial<4, true><<<O::tiles(n, 128), 128>>>(a, b, c.headX, n, ng);
            else
                O::nativeSerial<4, false><<<O::tiles(n, 128), 128>>>(a, b, c.headX, n, ng);
        }
        CK(cudaGetLastError());
    } else if (small) {
        const auto& bank = banks[0];
        O::HeadPack weights{reinterpret_cast<uint4*>(block.data), reinterpret_cast<half2*>(block.data + meta[0])};
        if (block.prepare) {
            O::packSmall<<<512, 256>>>(bank, weights, k);
            CK(cudaGetLastError());
        }
        O::pipeGemv<4, 32, 4><<<O::tiles(bank.cols, 4), 160>>>(weights, c.headX, bank.bias, bank.dst, bank.cols, k);
        CK(cudaGetLastError());
    } else if (gated) {
        const int n = p.n[0];
        if (m < 32)
            O::launchNative<1, 4, 4, 1, 2>(c.x, banks[0], banks[1], p.b[0], p.b[1], p.out[0], m, n, k);
        else
            O::launchNative<2, 4, 2, 2, 2>(c.x, banks[0], banks[1], p.b[0], p.b[1], p.out[0], m, n, k);
        CK(cudaGetLastError());
    } else if (count == 1)
        CK(O::gemm(c.x, p.w[0], p.b[0], p.out[0], m, p.n[0], k));
    else {
        dim3 grid(O::tiles(m, 128), end);
        if (tail)
            O::groupProject<true><<<grid, 128>>>(c.x, p, m, k);
        else
            O::groupProject<false><<<grid, 128>>>(c.x, p, m, k);
        CK(cudaGetLastError());
    }
    if (audit) {
        for (int j = 0; j < (gated ? 1 : count); j++) {
            int n = p.n[j];
            size_t ne = size_t(m) * n;
            auto tmp = alloc<half>(ne);
            auto raw = gated ? nullptr : alloc<float>(ne);
            auto bank = [](const PpBank& b) { return AuditBank{b.w, b.scale, b.offset, b.bias}; };
            CK(runAuditGate(snapshot, bank(banks[j]), bank(banks[gated ? 1 : j]), tmp, m, n, k, 64, raw, nullptr));
            auto bad = alloc<unsigned>(1);
            CK(cudaMemset(bad, 0, 4));
            compareW4<<<128, 256>>>(p.out[j], gated ? tmp : nullptr, raw, p.b[j], n, int(ne), bad);
            unsigned mismatches;
            CK(cudaMemcpy(&mismatches, bad, 4, cudaMemcpyDeviceToHost));
            fprintf(stderr, "W4CHECK m=%d k=%d n=%d gated=%d member=%d/%d elements=%zu bad=%u\n", m, k, n, gated, j,
                    count, ne, mismatches);
            if (mismatches)
                abort();
            CK(cudaFree(bad));
            CK(cudaFree(tmp));
            CK(cudaFree(raw));
        }
        CK(cudaFree(snapshot));
    }
    return 1;
}
