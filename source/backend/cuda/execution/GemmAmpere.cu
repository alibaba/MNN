// Copyright © 2018, Alibaba Group Holding Limited
#include "GemmAmpere.cuh"

#include <cutlass/gemm/device/gemm.h>
#include <new>
#include <memory>
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include <cutlass/gemm/device/gemm_batched.h>
#include "../examples/45_dual_gemm/device/dual_gemm.h"
#endif

namespace MNN {
namespace CUDA {
namespace {

using Half = cutlass::half_t;
using RowMajor = cutlass::layout::RowMajor;
using ColumnMajor = cutlass::layout::ColumnMajor;

// FP32 accumulator: the fp16 reduction is measurably lossy, so the 2x MMA rate is not taken.
// The tile is chosen by wave quantization, not by model shape: cost is the number of
// full waves times the work per block, so a grid that barely spills into an extra wave
// loses to a smaller tile that fits.
template <int TM, int TN, int TK, int WM, int WN, int WK, int ST>
struct F32Tile {
    using Epi = cutlass::epilogue::thread::LinearCombination<Half, 8, float, float>;
    using Gemm = cutlass::gemm::device::Gemm<
        Half, RowMajor, Half, ColumnMajor, Half, RowMajor, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<TM, TN, TK>, cutlass::gemm::GemmShape<WM, WN, WK>,
        cutlass::gemm::GemmShape<16, 8, 16>, Epi,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, ST, 8, 8, false>;
    static constexpr int kArea = TM * TN;
};

using F32Small = F32Tile<64, 64, 32, 32, 32, 32, 4>;
using F32Narrow = F32Tile<64, 128, 32, 32, 64, 32, 4>;
using F32Square = F32Tile<128, 128, 32, 64, 64, 32, 3>;
using F32Square4 = F32Tile<128, 128, 32, 64, 64, 32, 4>;
using F32Tall = F32Tile<256, 128, 32, 64, 64, 32, 3>;
using F32Wide = F32Tile<128, 256, 32, 64, 64, 32, 3>;

using EpiF32 = cutlass::epilogue::thread::LinearCombination<Half, 8, float, float>;
using GemmFloat = cutlass::gemm::device::Gemm<
    Half, RowMajor, Half, ColumnMajor, Half, RowMajor, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<32, 32, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>, EpiF32,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3, 8, 8, false>;

struct Op {
    virtual ~Op() = default;
    virtual bool init(const void* a, const void* b, const void* bias, void* c,
                      int rows, int columns, int depth) = 0;
    virtual bool run(cudaStream_t stream) = 0;
};

template <typename G>
struct OpImpl : Op {
    G gemm;
    bool init(const void* a, const void* b, const void* bias, void* c,
              int rows, int columns, int depth) override {
        const cutlass::gemm::GemmCoord problem(rows, columns, depth);
        const typename G::Arguments args(problem,
            {static_cast<const Half*>(a), depth}, {static_cast<const Half*>(b), depth},
            {static_cast<const Half*>(bias), 0}, {static_cast<Half*>(c), columns},
            {typename G::ElementAccumulator(1.0f), typename G::ElementAccumulator(1.0f)}, 1);
        return gemm.can_implement(args) == cutlass::Status::kSuccess &&
               gemm.initialize(args) == cutlass::Status::kSuccess;
    }
    bool run(cudaStream_t stream) override { return gemm.run(stream) == cutlass::Status::kSuccess; }
};

int deviceSMs() {
    int device = 0, count = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return 0;
    return count;
}

struct Candidate { int tm, tn, area; Op* (*make)(); };

template <typename T>
Op* makeOp() { return new (std::nothrow) OpImpl<typename T::Gemm>(); }

// Ordered by descending tile area so an exact cost tie prefers fewer, larger blocks.
const Candidate kCandidates[] = {
    {256, 128, F32Tall::kArea, makeOp<F32Tall>},
    {128, 256, F32Wide::kArea, makeOp<F32Wide>},
    {128, 128, F32Square::kArea, makeOp<F32Square>},
    {128, 128, F32Square4::kArea, makeOp<F32Square4>},
    {64, 128, F32Narrow::kArea, makeOp<F32Narrow>},
    {64, 64, F32Small::kArea, makeOp<F32Small>},
};

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
using QkvTile = cutlass::gemm::GemmShape<128, 64, 32>;
using DenseQkv = cutlass::gemm::device::GemmBatched<
    Half, RowMajor, Half, ColumnMajor, Half, RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    QkvTile, cutlass::gemm::GemmShape<32, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>, EpiF32, cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle, 3>;
using QkvKernel = DenseQkv::GemmKernel;
struct QkvBatch { DenseProjection projections[3]; };

__global__ void __launch_bounds__(QkvKernel::kThreadCount) cachedQkvGemm(
    QkvKernel::Params params, QkvBatch batch, int sliceWidth, int depth, int querySlices,
    QkvKernel::Epilogue::OutputTileIterator::Params kvOutputLayout) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int slice = blockIdx.z;
    const int index = slice < querySlices ? 0 : 1 + slice - querySlices;
    const int offset = index == 0 ? slice * sliceWidth : 0;
    const DenseProjection& proj = batch.projections[index];
    // The slices share the same tile grid but Q retains its full output row stride.
    if (index != 0) params.params_D = kvOutputLayout;
    params.ref_B = {static_cast<Half*>(const_cast<void*>(proj.weight)) + size_t(offset) * depth, depth};
    params.ref_C = {static_cast<Half*>(const_cast<void*>(proj.bias)) + offset, 0};
    params.ref_D = {static_cast<Half*>(proj.output) + offset, proj.columns};
    extern __shared__ __align__(16) char storage[];
    QkvKernel()(params, *reinterpret_cast<QkvKernel::SharedStorage*>(storage));
#endif
}

// DualGemm presents both projections after their FP16 epilogues. The table applies
// the same SiLU rounding as a materialized unary op before the final product.
struct GateUpProduct {
    using ElementOutput = Half;
    using ElementAccumulator = Half;
    using ElementCompute = float;
    static constexpr int kCount = 8;
    using FragmentOutput = cutlass::Array<Half, kCount>;
    using FragmentAccumulator = FragmentOutput;
    struct Params { const half* table; };
    const half* table;

    CUTLASS_HOST_DEVICE explicit GateUpProduct(const Params& params) : table(params.table) {}
    CUTLASS_DEVICE Half operator()(Half gate, Half up) const {
        return Half(__half2float(table[gate.raw()]) * float(up));
    }
    CUTLASS_DEVICE FragmentOutput operator()(const FragmentAccumulator& gate, const FragmentAccumulator& up) const {
        FragmentOutput output;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kCount; ++i) output[i] = (*this)(gate[i], up[i]);
        return output;
    }
};
using DenseGateUp = cutlass::gemm::device::DualGemm<
    Half, RowMajor, Half, ColumnMajor, ColumnMajor, Half, RowMajor, float, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<32, 32, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>, EpiF32, EpiF32, GateUpProduct,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>, 4, false, false, false>;
#endif

} // namespace

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
bool runDenseQkv(const void* input, const DenseProjection (&projections)[3], int rows, int depth, cudaStream_t stream) {
    const auto& q = projections[0];
    const int width = projections[1].columns;
    const int querySlices = q.columns / width;
    const cutlass::gemm::GemmCoord problem(rows, width, depth);
    QkvKernel::ThreadblockSwizzle swizzle;
    const auto tiles = swizzle.get_tiled_shape(problem, {QkvTile::kM, QkvTile::kN, QkvTile::kK}, querySlices + 2);
    QkvKernel::Params params(problem, tiles, {static_cast<Half*>(const_cast<void*>(input)), depth}, 0,
        {static_cast<Half*>(const_cast<void*>(q.weight)), depth}, 0,
        {static_cast<Half*>(const_cast<void*>(q.bias)), 0}, 0, {static_cast<Half*>(q.output), q.columns}, 0,
        {1.f, 1.f}, querySlices + 2);
    static_assert(sizeof(QkvKernel::SharedStorage) <= 48 * 1024, "QKV shared storage exceeds static launch limit");
    QkvBatch batch{{q, projections[1], projections[2]}};
    cachedQkvGemm<<<swizzle.get_grid_shape(tiles), QkvKernel::kThreadCount, sizeof(QkvKernel::SharedStorage), stream>>>(
        params, batch, width, depth, querySlices, QkvKernel::Epilogue::OutputTileIterator::Params(RowMajor(width)));
    return cudaPeekAtLastError() == cudaSuccess;
}

bool runDenseGateUp(const void* input, const void* gate, const void* gateBias, const void* up, const void* upBias,
                    const void* siluTable, void* output, int rows, int columns, int depth, cudaStream_t stream) {
    DenseGateUp::Arguments args(cutlass::gemm::DualGemmMode::kGemm, {rows, columns, depth},
        {static_cast<const Half*>(input), depth}, {static_cast<const Half*>(gate), depth},
        {static_cast<const Half*>(gateBias), 0}, {nullptr, columns}, {static_cast<const Half*>(up), depth},
        {static_cast<const Half*>(upBias), 0}, {nullptr, columns}, {static_cast<Half*>(output), columns},
        {1.f, 1.f}, {1.f, 1.f}, {static_cast<const half*>(siluTable)}, 1);
    DenseGateUp gemm;
    return gemm.initialize(args, nullptr, stream) == cutlass::Status::kSuccess &&
           gemm.run(stream) == cutlass::Status::kSuccess;
}
#endif

struct GemmAmpere::Impl {
    std::unique_ptr<Op> op;
};

GemmAmpere::GemmAmpere() : mImpl(new Impl) {}
GemmAmpere::~GemmAmpere() = default;

bool GemmAmpere::initialize(const void* input, const void* weight, const void* bias, void* output,
                            int rows, int columns, int depth) {
    if (!input || !weight || !bias || !output || rows <= 0 || columns < 8 || depth < 8 ||
        rows % 8 || columns % 8 || depth % 8) {
        return false;
    }
    mImpl->op.reset();
    constexpr int NC = int(sizeof(kCandidates) / sizeof(kCandidates[0]));
    const int sms = deviceSMs();
    if (sms > 0) {
        long cost[NC];
        int order[NC];
        for (int i = 0; i < NC; ++i) {
            const Candidate& c = kCandidates[i];
            const long blocks = long((rows + c.tm - 1) / c.tm) * ((columns + c.tn - 1) / c.tn);
            cost[i] = ((blocks + sms - 1) / sms) * c.area;
            order[i] = i;
        }
        // Stable insertion sort keeps the descending-area order on ties, so an equal
        // wave cost prefers fewer, larger blocks.
        for (int i = 1; i < NC; ++i) {
            const int key = order[i];
            int j = i - 1;
            while (j >= 0 && cost[order[j]] > cost[key]) { order[j + 1] = order[j]; --j; }
            order[j + 1] = key;
        }
        for (int i = 0; i < NC; ++i) {
            std::unique_ptr<Op> op(kCandidates[order[i]].make());
            if (op && op->init(input, weight, bias, output, rows, columns, depth)) {
                mImpl->op = std::move(op);
                return true;
            }
        }
    }
    std::unique_ptr<Op> op(new (std::nothrow) OpImpl<GemmFloat>());
    if (op && op->init(input, weight, bias, output, rows, columns, depth)) {
        mImpl->op = std::move(op);
        return true;
    }
    return false;
}

bool GemmAmpere::run(cudaStream_t stream) {
    return mImpl->op && mImpl->op->run(stream);
}

} // namespace CUDA
} // namespace MNN
