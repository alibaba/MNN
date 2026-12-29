// Copyright © 2026, Alibaba Group Holding Limited

#include "MNNRvvPrefill.hpp"
#ifdef MNN_USE_TORQ_TILE
#include "backend/cpu/riscv/xuantie/torq-tile/MNNTorqTileOps.hpp"
#endif

namespace MNN {

// Both registration entry points use the base RVV ISA for these kernels.
void MNNRvvInitializeCommonFunctions(CoreFunctions* core) {
    MNNRvvInitPackedNorm(core);
#ifdef MNN_USE_TORQ_TILE
    MNNTorqTileInitializeFunctions(core);
#endif
}

} // namespace MNN
