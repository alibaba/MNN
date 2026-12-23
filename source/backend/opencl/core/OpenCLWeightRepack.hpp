//
//  OpenCLWeightRepack.hpp
//  MNN
//
//  Created by MNN on 2026/12/21.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_LOW_MEMORY
#ifndef MNN_OPENCL_BUFFER_CLOSED

#ifndef OpenCLWeightRepack_hpp
#define OpenCLWeightRepack_hpp

#include <cstddef>
#include <cstdint>

namespace MNN {
namespace OpenCL {

// Returns true when single-threaded CPU int4/int8 weight repack is supported on this
// architecture and not disabled via MNN_OPENCL_CPU_REPACK=0.
bool isOpenCLQuantCpuRepackEnabled();

// Single-threaded, memory-bandwidth-bound repack from row-major 4-bit weights
// directly into OpenCL's native [OC/8, IC/4, 4_ic, 8_oc] Image2D/Buffer layout.
// Avoids staging buffers, GPU repack shader compiles, and multi-thread CPU contention.
void repackRowMajorInt4ToOpenCL(uint8_t* dst, const uint8_t* srcRowMajor, int oc, int ic, size_t dstRowPitchBytes);

// Single-threaded, memory-bandwidth-bound repack from row-major 8-bit weights
// directly into OpenCL's native [OC/8, IC/4, 4_ic, 8_oc] Image2D/Buffer layout.
void repackRowMajorInt8ToOpenCL(uint8_t* dst, const uint8_t* srcRowMajor, int oc, int ic, size_t dstRowPitchBytes);

// Packs dequantization scale/offset into OpenCL's FP16 layout [blockSize, numAlphaPack, (scale, offset)]
// followed by the trailing float coef. Returns the computed coef.
float packDequantScaleOffsetFp16(uint8_t* dst, const float* srcAlpha, int numAlpha, int numAlphaPack, int blockSize,
                                 bool asymmetric, int numQuantBit);

} // namespace OpenCL
} // namespace MNN

#endif /* OpenCLWeightRepack_hpp */
#endif /* MNN_OPENCL_BUFFER_CLOSED */
#endif /* MNN_LOW_MEMORY */
