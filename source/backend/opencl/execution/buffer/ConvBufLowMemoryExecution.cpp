//  ConvBufLowMemoryExecution.cpp
//
//  Created by MNN on 2023/10/12.
//  Copyright © 2018, Alibaba Group Holding Limited
//
#ifdef MNN_LOW_MEMORY
#ifndef MNN_OPENCL_BUFFER_CLOSED
#include "ConvBufLowMemoryExecution.hpp"
#include "SharedGatherBufExecution.hpp"
#include "backend/opencl/core/OpenCLWeightRepack.hpp"
#include "backend/opencl/core/runtime/OpenCLRuntime.hpp"
// #define LOG_VERBOSE
namespace MNN {
namespace OpenCL {
#define PACK_COUT 8
#define PACK_CIN 4

static int storageBits(int bits) {
#ifndef MNN_SUPPORT_SUB4BIT_WEIGHT
    if (bits == 2 || bits == 3) return 8;
#endif
    return bits;
}

static const char* lowMemoryGemmProgram(int quantBit, int batchTile) {
    if (quantBit == 8) {
        return "gemm_conv1x1_int8_b4_buf";
    }
    return batchTile == 8 ? "gemm_conv1x1_int4_b8_buf" : "gemm_conv1x1_int4_b4_buf";
}

// Measured winners for the int4 gemm kernels; handing them to the tuner keeps Wide from sweeping the
// full grid. Only the 4-bit programs have a shortlist, so 8-bit weights fall back to the full sweep.
static LwsShortlist2D lowMemoryGemmLwsShortlist(GpuType gpuType, int quantBit, int batchTile) {
    if (quantBit == 8) {
        return LwsShortlist2D();
    }
    static const uint32_t adrenoB4[][2] = {{4, 32}, {4, 64}, {1, 128}, {2, 128}, {2, 256}};
    static const uint32_t adrenoB8[][2] = {{8, 8}, {8, 16}, {2, 64}, {1, 128}};
    static const uint32_t maliB4[][2] = {{1, 16}, {2, 16}, {1, 32}, {1, 64}};
    static const uint32_t maliB8[][2] = {{1, 16}, {1, 32}, {1, 64}};
    if (batchTile == 8) {
        return makeLwsShortlist(gpuType, adrenoB8, maliB8);
    }
    return makeLwsShortlist(gpuType, adrenoB4, maliB4);
}

static LwsShortlist2D inverseQuantWeightLwsShortlist(GpuType gpuType) {
    static const uint32_t adrenoPool[][2] = {{1, 64}, {1, 128}, {2, 128}};
    static const uint32_t maliPool[][2] = {{1, 64},  {2, 8},   {2, 32},  {2, 64}, {2, 128},
                                           {4, 128}, {8, 128}, {16, 64}, {64, 8}};
    return makeLwsShortlist(gpuType, adrenoPool, maliPool);
}

struct FPWeightGemmShape {
    int area;
    int m;
    int n;
    int k;
    int alignM;
    int alignN;
    int alignK;
};

static FPWeightGemmShape getFPWeightGemmShape(const std::vector<int>& inputShape, const std::vector<int>& outputShape,
                                              int inputChannels, int outputChannels) {
    FPWeightGemmShape shape;
    shape.area = inputShape.at(1) * inputShape.at(2);
    shape.m = outputShape.at(0) * shape.area;
    shape.n = outputChannels;
    shape.k = inputChannels;
    int alignN = outputChannels > 1024 ? 128 : (outputChannels > 512 ? 64 : (outputChannels > 96 ? 32 : 16));
    const float ratio = 1.0 * shape.m / 1024.0 * shape.n / 1024.0 * shape.k / 1024.0;
    int alignM = shape.m > 1024 && ratio >= 1.0 ? 128 : (shape.m > 512 && ratio >= 0.1 ? 64 : (shape.m > 96 ? 32 : 16));
    shape.alignM = ROUND_UP(shape.m, alignM);
    shape.alignN = ROUND_UP(shape.n, alignN);
    shape.alignK = ROUND_UP(shape.k, 4);
    return shape;
}

// set mDequantScale mDequantOffset mNumQuantBit mFilterDataPtr from mConv2dParams
std::shared_ptr<ConvolutionCommon::Int8Common> ConvBufLowMemoryExecution::getInfoFromOpLowMemory(void* weight_ptr) {
    auto quanCommon = ConvolutionCommon::load(mOp, this->backend(), false, true, weight_ptr);
    if (quanCommon == nullptr) {
        mValid = false;
        auto staticMapAlloc = mOpenCLBackend->getStaticAllocatorMMap();
        if (mOpenCLBackend->getRuntime()->hint().useCachedMmap && staticMapAlloc != nullptr) {
            staticMapAlloc->setRemove(true);
        }
        return nullptr;
    }
    // set mResource->mNumQuantBit
    if (quanCommon->canUseInt2) {
        mResource->mNumQuantBit = 2;
    } else if (quanCommon->canUseInt3) {
        mResource->mNumQuantBit = 3;
    } else if (quanCommon->canUseInt4) {
        mResource->mNumQuantBit = 4;
    } else {
        mResource->mNumQuantBit = 8;
    }
    if (mOp->main_as_Convolution2D()->common()->inputCount() > 0) {
        mResource->mInputChannel = mOp->main_as_Convolution2D()->common()->inputCount();
    } else {
        mResource->mInputChannel = quanCommon->weight.size() /
                                   (mResource->mKernelWidth * mResource->mKernelHeight * mResource->mOutputChannel);
    }
    // src of alpha in CPU
    float* dequantAlpha = quanCommon->alpha.get();
    int totalCount = quanCommon->alphaSize;
    int soSize = 1;
    if (quanCommon->asymmetric) {
        soSize = 2;
        totalCount /= 2;
        mResource->mBuildOptions.emplace("-DASYMMETRIC");
    }
    int numAlpha = mResource->mOutputChannel;
    mResource->mBlockSize = totalCount / numAlpha;
    // set mDequantScale mDequantOffset
    int numAlphaPack = ROUND_UP(numAlpha, 4);
    int fpBytes = mOpenCLBackend->fpBytes();
    int buffer_size = mResource->mBlockSize * numAlphaPack * fpBytes * soSize + sizeof(float);

    auto staticMapAlloc = mOpenCLBackend->getStaticAllocatorMMap();
    const bool useMmapPool = mOpenCLBackend->getRuntime()->hint().useCachedMmap && staticMapAlloc != nullptr;
    cl_int resScaleOffset = CL_SUCCESS;
    float coef = 1.0f;

    if (mOpenCLBackend->getRuntime()->hint().useCachedMmap > 1) {
        if (useMmapPool) {
            mResource->mDequantScaleOffsetBuffer = staticMapAlloc.get()->allocBuffer(buffer_size);
        } else {
            mResource->mDequantScaleOffsetBuffer.reset(new cl::Buffer(
                mOpenCLBackend->getOpenCLRuntime()->context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, buffer_size));
        }
        if (nullptr == mResource->mDequantScaleOffsetBuffer) {
            mValid = false;
            return nullptr;
        }
        void* dequantScaleOffsetBufferMap = mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
            *mResource->mDequantScaleOffsetBuffer.get(), true, CL_MAP_READ, 0, buffer_size, nullptr, nullptr,
            &resScaleOffset);
        if (dequantScaleOffsetBufferMap == nullptr || resScaleOffset != CL_SUCCESS) {
            MNN_ERROR("Map error dequantScaleOffsetBufferMap == nullptr \n");
            mValid = false;
            return nullptr;
        }
        if (fpBytes == 2) {
            float* coefMapPtr = (float*)(((half_float::half*)dequantScaleOffsetBufferMap) +
                                         (numAlphaPack * mResource->mBlockSize * soSize));
            coef = coefMapPtr[0];
        } else {
            coef = ((float*)dequantScaleOffsetBufferMap)[(numAlphaPack * mResource->mBlockSize * soSize)];
        }
        mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(
            *mResource->mDequantScaleOffsetBuffer.get(), dequantScaleOffsetBufferMap);
    } else {
        if (nullptr == dequantAlpha) {
            dequantAlpha = const_cast<float*>(quanCommon->getAlphaFloat());
        }
        if (nullptr == dequantAlpha) {
            MNN_ERROR("getInfoFromOpLowMemory: null dequantAlpha\n");
            mValid = false;
            return nullptr;
        }
        std::vector<uint8_t> alphaHost(static_cast<size_t>(buffer_size));
        uint8_t* dstPtr = alphaHost.data();
        if (fpBytes == 2) {
            coef = packDequantScaleOffsetFp16(dstPtr, dequantAlpha, numAlpha, numAlphaPack, mResource->mBlockSize,
                                              quanCommon->asymmetric, mResource->mNumQuantBit);
        } else {
            auto* dst32 = reinterpret_cast<float*>(dstPtr);
            if (quanCommon->asymmetric) {
                for (int i = 0; i < numAlpha; ++i) {
                    auto srcZ = dequantAlpha + i * mResource->mBlockSize * 2;
                    for (int j = 0; j < mResource->mBlockSize; ++j) {
                        float o = srcZ[2 * j + 0];
                        float s = srcZ[2 * j + 1];
                        // For int4, absorb -8 bias into offset: offset_new = offset - 8 * scale
                        if (mResource->mNumQuantBit == 4) {
                            o = o - 8.0f * s;
                        }
                        dst32[(j * numAlphaPack + i) * 2] = s * coef;
                        dst32[(j * numAlphaPack + i) * 2 + 1] = o * coef;
                    }
                }
            } else {
                for (int i = 0; i < numAlpha; ++i) {
                    auto srcZ = dequantAlpha + i * mResource->mBlockSize;
                    for (int j = 0; j < mResource->mBlockSize; ++j) {
                        dst32[j * numAlphaPack + i] = srcZ[j] * coef;
                    }
                }
            }
            dst32[numAlphaPack * mResource->mBlockSize * soSize] = coef;
        }
        if (useMmapPool) {
            mResource->mDequantScaleOffsetBuffer = staticMapAlloc.get()->allocBuffer(buffer_size);
            if (nullptr == mResource->mDequantScaleOffsetBuffer) {
                mValid = false;
                return nullptr;
            }
            resScaleOffset = mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueWriteBuffer(
                *mResource->mDequantScaleOffsetBuffer.get(), CL_TRUE, 0, static_cast<size_t>(buffer_size), dstPtr);
            if (resScaleOffset != CL_SUCCESS) {
                MNN_ERROR("Write error dequantScaleOffsetBuffer %d\n", resScaleOffset);
                mValid = false;
                return nullptr;
            }
        } else {
            mResource->mDequantScaleOffsetBuffer.reset(
                new cl::Buffer(mOpenCLBackend->getOpenCLRuntime()->context(), CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                               static_cast<size_t>(buffer_size), static_cast<void*>(dstPtr), &resScaleOffset));
            if (mResource->mDequantScaleOffsetBuffer == nullptr || resScaleOffset != CL_SUCCESS) {
                MNN_ERROR("Alloc error dequantScaleOffsetBuffer %d\n", resScaleOffset);
                mValid = false;
                return nullptr;
            }
        }
    }
    mResource->mCoef = coef;
    // set mFilterDataPtr
    mFilterDataPtr = (void*)quanCommon->weight.get();
    return quanCommon;
}

static std::set<std::string> quantWeightBuildOptions(int quantBit) {
    std::set<std::string> buildOptions;
    if (quantBit == 8) {
        buildOptions.emplace("-DUSE_LOW_BIT_WEIGHT_INT8");
    } else if (quantBit == 4) {
        buildOptions.emplace("-DUSE_LOW_BIT_WEIGHT_INT4");
    } else if (quantBit == 3) {
        buildOptions.emplace("-DUSE_LOW_BIT_WEIGHT_INT3");
    } else if (quantBit == 2) {
        buildOptions.emplace("-DUSE_LOW_BIT_WEIGHT_INT2");
    }
    return buildOptions;
}

bool ConvBufLowMemoryExecution::convertToQuantWeight1x1Buffer(cl::Buffer input) {
#ifdef LOG_VERBOSE
    MNN_PRINT("start convertToQuantWeight1x1Buffer !\n");
#endif
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    std::string kernelName = "conv2d_1x1_weight_quant_buffer";
    if (mResource->mUseImage) {
        kernelName = "conv2d_1x1_weight_quant_image";
    }
    auto buildOptions = quantWeightBuildOptions(mResource->mNumQuantBit);

    mBufferToConv1x1Kernel =
        runtime->buildKernelWithCache("buffer_convert_quant", kernelName, buildOptions, mOpenCLBackend->getPrecision());
    if (mBufferToConv1x1Kernel == nullptr) {
        return false;
    }
    auto kernel = mBufferToConv1x1Kernel->get();
    uint32_t gws[2] = {static_cast<uint32_t>(UP_DIV(mResource->mInputChannel, PACK_CIN)),
                       static_cast<uint32_t>(UP_DIV(mResource->mOutputChannel, PACK_COUT))};

    uint32_t idx = 0;
    cl_int ret = CL_SUCCESS;
    ret |= kernel.setArg(idx++, gws[0]);
    ret |= kernel.setArg(idx++, gws[1]);
    ret |= kernel.setArg(idx++, input);
    if (mResource->mUseImage) {
        ret |= kernel.setArg(idx++, *mResource->mKernelImage.get());
    } else {
        ret |= kernel.setArg(idx++, *mResource->mKernelBuffer.get());
    }
    ret |= kernel.setArg(idx++, mResource->mInputChannel);
    ret |= kernel.setArg(idx++, mResource->mOutputChannel);
    MNN_CHECK_CL_SUCCESS(ret, "setArg convertToQuantWeight1x1Buffer");

    const uint32_t maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mBufferToConv1x1Kernel));
    const std::vector<uint32_t> lws = {16, std::max((uint32_t)1, maxWorkGroupSize / 16)};

    cl::Event event;
    cl_int res;

    std::vector<uint32_t> roundUpGroupWorkSize(lws.size());
    for (size_t i = 0; i < lws.size(); ++i) {
        roundUpGroupWorkSize[i] = ROUND_UP(gws[i], lws[i]);
    }

    res = runtime->commandQueue().enqueueNDRangeKernel(kernel, cl::NullRange,
                                                       cl::NDRange(roundUpGroupWorkSize[0], roundUpGroupWorkSize[1]),
                                                       cl::NDRange(lws[0], lws[1]), nullptr, &event);

    MNN_CHECK_CL_SUCCESS(res, "convertToQuantWeight1x1Buffer");
    if (res != CL_SUCCESS) {
        return false;
    }
    event.wait();

#ifdef LOG_VERBOSE
    MNN_PRINT("end convertToQuantWeight1x1Buffer !\n");
#endif
    return true;
}

static void computeQuant1x1Sizes(int quantBit, size_t origBytes, int oc, int ic, size_t& stagingSize,
                                 size_t& outputSize, size_t& cpySize, int& actualPackCin) {
    stagingSize = origBytes;
    outputSize = origBytes;
    cpySize = static_cast<size_t>(oc) * static_cast<size_t>(ic);
    actualPackCin = PACK_CIN;
    if (quantBit == 4) {
        stagingSize /= 2;
        outputSize /= 2;
        cpySize = UP_DIV(cpySize, 2);
    } else if (quantBit == 3) {
        // int3 case: 3/8 byte per weight in packed output, staging is 1B per weight
        outputSize = (outputSize * 3) / 8;
        actualPackCin = PACK_CIN * 2; // 8, forces image off for w3 (vload12 hard on image)
    } else if (quantBit == 2) {
        // int2 case: 1/4 byte per weight in packed output, staging is 1B per weight
        outputSize /= 4;
        actualPackCin = PACK_CIN * 2; // 8
    } else if (quantBit == 8) {
        actualPackCin /= 2;
    }
}

// set mKernelBuffer for the 1x1 kernels
void ConvBufLowMemoryExecution::set1x1WeightLowMemory() {
    bool preAllocGpuMem = mResource->mInputChannel != 0 && mResource->mConv2dParams->quanParameter();
    std::shared_ptr<ConvolutionCommon::Int8Common> quanCommon;
    if (preAllocGpuMem) {
        mResource->mNumQuantBit = mResource->mConv2dParams->quanParameter()->aMaxOrBits();
        if (mResource->mNumQuantBit == 0) {
            // support old model for external weight file with int4/int8 quant
            mResource->mNumQuantBit = ConvolutionCommon::getQuantBitFromExternalFile(mOp);
        }
        mResource->mNumQuantBit = storageBits(mResource->mNumQuantBit);
    } else {
        quanCommon = getInfoFromOpLowMemory(nullptr);
        if (mValid == false) {
            return;
        }
    }
    const int plannedQuantBit = mResource->mNumQuantBit;
    const bool stNeon = isOpenCLQuantCpuRepackEnabled() && (plannedQuantBit == 4 || plannedQuantBit == 8) &&
                        (mResource->mInputChannel % 4 == 0) && mResource->mOutputChannel > 0 &&
                        mResource->mInputChannel > 0;
    if (!stNeon) {
        mOpenCLBackend->getOpenCLRuntime()->submitPrebuild(
            "buffer_convert_quant", quantWeightBuildOptions(mResource->mNumQuantBit), mOpenCLBackend->getPrecision(),
            nullptr, nullptr, true, true);
    }
    cl_int res = CL_SUCCESS;
    std::shared_ptr<Tensor> filterBuffer(Tensor::createDevice<float>(
        {ROUND_UP(mResource->mOutputChannel, PACK_COUT), ROUND_UP(mResource->mInputChannel, PACK_CIN), 1, 1}));
    const size_t orig_bytes = filterBuffer->usize() / sizeof(float); // OC_align * IC_align bytes (1B per weight)
    size_t staging_size = 0;
    size_t output_size = 0;
    size_t cpy_size = 0;
    int actual_packCin = PACK_CIN;
    computeQuant1x1Sizes(mResource->mNumQuantBit, orig_bytes, mResource->mOutputChannel, mResource->mInputChannel,
                         staging_size, output_size, cpy_size, actual_packCin);
    if (mOpenCLBackend->getRuntime()->hint().useCachedMmap <= 1) {
        if (stNeon) {
            if (quanCommon == nullptr && preAllocGpuMem) {
                quanCommon = getInfoFromOpLowMemory(nullptr);
                if (!mValid) {
                    return;
                }
            }
            if (mFilterDataPtr == nullptr) {
                MNN_ERROR("set1x1WeightLowMemory: null mFilterDataPtr\n");
                mValid = false;
                return;
            }
            const int quantBit = mResource->mNumQuantBit;
            if (quantBit != plannedQuantBit) {
                computeQuant1x1Sizes(quantBit, orig_bytes, mResource->mOutputChannel, mResource->mInputChannel,
                                     staging_size, output_size, cpy_size, actual_packCin);
            }
            if (quantBit == 4 || quantBit == 8) {
                const size_t needBytes = (quantBit == 4) ? static_cast<size_t>(mResource->mOutputChannel) *
                                                               static_cast<size_t>(mResource->mInputChannel / 2)
                                                         : static_cast<size_t>(mResource->mOutputChannel) *
                                                               static_cast<size_t>(mResource->mInputChannel);
                if (quanCommon != nullptr && static_cast<size_t>(quanCommon->weight.size()) < needBytes) {
                    MNN_ERROR("set1x1WeightLowMemory: weight size %zu < required %zu\n",
                              static_cast<size_t>(quanCommon->weight.size()), needBytes);
                    mValid = false;
                    return;
                }
                if (UP_DIV(mResource->mInputChannel, actual_packCin) <= 16384 &&
                    ROUND_UP(mResource->mOutputChannel, PACK_COUT) <= 16384) {
                    mResource->mUseImage = true;
                }
                auto staticMapAlloc = mOpenCLBackend->getStaticAllocatorMMap();
                const bool useMmapPool =
                    mOpenCLBackend->getRuntime()->hint().useCachedMmap && staticMapAlloc != nullptr;
                auto& queue = mOpenCLBackend->getOpenCLRuntime()->commandQueue();
                const uint8_t* srcBytes = reinterpret_cast<const uint8_t*>(mFilterDataPtr);
                const size_t srcRowBytes = (quantBit == 4) ? static_cast<size_t>(mResource->mInputChannel / 2)
                                                           : static_cast<size_t>(mResource->mInputChannel);
                auto repackWeight = [&](uint8_t* dstPtr, const uint8_t* stripSrc, int stripOc, size_t rowPitch) {
                    if (quantBit == 4) {
                        repackRowMajorInt4ToOpenCL(dstPtr, stripSrc, stripOc, mResource->mInputChannel, rowPitch);
                    } else {
                        repackRowMajorInt8ToOpenCL(dstPtr, stripSrc, stripOc, mResource->mInputChannel, rowPitch);
                    }
                };
#ifdef CL_MAP_WRITE_INVALIDATE_REGION
                const cl_map_flags mapFlags = CL_MAP_WRITE_INVALIDATE_REGION;
#else
                const cl_map_flags mapFlags = CL_MAP_WRITE;
#endif
                // Cap temporary staging for non-mmap DMA upload to 4 MiB so large layers (e.g.
                // lm_head) do not spike peak RSS, while keeping pure device-only CL_MEM_READ_WRITE
                // targets without Adreno DMA-BUF RssFile pinning.
                constexpr size_t kMaxChunkBytes = 4 * 1024 * 1024;
                if (mResource->mUseImage) {
                    const size_t w = UP_DIV(mResource->mInputChannel, actual_packCin);
                    const size_t h = UP_DIV(mResource->mOutputChannel, PACK_COUT);
                    if (useMmapPool) {
                        std::shared_ptr<cl::Image> img = staticMapAlloc.get()->allocImage(w, h, CL_SIGNED_INT32);
                        if (img != nullptr) {
                            size_t rowPitch = 0, slicePitch = 0;
                            cl_int mapErr = CL_SUCCESS;
                            void* dstPtr = queue.enqueueMapImage(*img.get(), CL_TRUE, mapFlags, {0, 0, 0}, {w, h, 1},
                                                                 &rowPitch, &slicePitch, nullptr, nullptr, &mapErr);
                            if (dstPtr != nullptr && mapErr == CL_SUCCESS) {
                                repackWeight(reinterpret_cast<uint8_t*>(dstPtr), srcBytes, mResource->mOutputChannel,
                                             rowPitch);
                                queue.enqueueUnmapMemObject(*img.get(), dstPtr);
                                mResource->mKernelImage = std::move(img);
                                return;
                            }
                            staticMapAlloc->recycle(img.get(), true);
                        }
                        // MmapPool::allocImage already advanced the mmap file offset; do not fall
                        // back to allocBuffer or a second GPU allocation, which would desync warm reload.
                        MNN_ERROR("set1x1WeightLowMemory: mmap Image2D alloc/map failed\n");
                        staticMapAlloc->setRemove(true);
                        mValid = false;
                        return;
                    } else {
                        // Non-mmap path: keep a pure device-only CL_MEM_READ_WRITE Image2D and never
                        // call enqueueMapImage/enqueueWriteImage on it (Adreno libCB pins DMA-BUF
                        // pages into RssFile for the lifetime of the Image2D on host access). Instead,
                        // repack into a <=4 MiB temporary staging Buffer and DMA-copy via CopyBufferToImage.
                        auto& ctx = mOpenCLBackend->getOpenCLRuntime()->context();
                        cl_int imgErr = CL_SUCCESS;
                        std::shared_ptr<cl::Image> img(new cl::Image2D(ctx, CL_MEM_READ_WRITE,
                                                                       cl::ImageFormat(CL_RGBA, CL_SIGNED_INT32), w, h,
                                                                       0, nullptr, &imgErr));
                        if (imgErr == CL_SUCCESS && img != nullptr) {
                            const size_t rowBytes = w * 16;
                            const size_t maxChunkH =
                                std::max<size_t>(1, std::min<size_t>(h, kMaxChunkBytes / rowBytes));
                            const size_t maxChunkBytes = maxChunkH * rowBytes;
                            cl_int stgErr = CL_SUCCESS;
                            cl::Buffer stagingBuf(ctx,
                                                  static_cast<cl_mem_flags>(CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR),
                                                  static_cast<cl::size_type>(maxChunkBytes), nullptr, &stgErr);
                            if (stgErr == CL_SUCCESS) {
                                bool uploadOk = true;
                                for (size_t y0 = 0; y0 < h; y0 += maxChunkH) {
                                    const size_t chunkH = std::min<size_t>(maxChunkH, h - y0);
                                    const size_t chunkBytes = chunkH * rowBytes;
                                    const int ocStart = static_cast<int>(y0 * PACK_COUT);
                                    const int chunkOc = std::min<int>(static_cast<int>(chunkH * PACK_COUT),
                                                                      mResource->mOutputChannel - ocStart);
                                    cl_int mapErr = CL_SUCCESS;
                                    void* stgPtr = queue.enqueueMapBuffer(stagingBuf, CL_TRUE, mapFlags, 0, chunkBytes,
                                                                          nullptr, nullptr, &mapErr);
                                    if (stgPtr == nullptr || mapErr != CL_SUCCESS) {
                                        uploadOk = false;
                                        break;
                                    }
                                    repackWeight(reinterpret_cast<uint8_t*>(stgPtr),
                                                 srcBytes + static_cast<size_t>(ocStart) * srcRowBytes, chunkOc,
                                                 rowBytes);
                                    queue.enqueueUnmapMemObject(stagingBuf, stgPtr);
                                    cl::Event copyEvent;
                                    cl_int copyErr = queue.enqueueCopyBufferToImage(
                                        stagingBuf, *img.get(), 0, {0, y0, 0}, {w, chunkH, 1}, nullptr, &copyEvent);
                                    if (copyErr != CL_SUCCESS) {
                                        uploadOk = false;
                                        break;
                                    }
                                    copyEvent.wait();
                                }
                                if (uploadOk) {
                                    mResource->mKernelImage = std::move(img);
                                    return;
                                }
                            }
                        }
                    }
                } else {
                    if (useMmapPool) {
                        std::shared_ptr<cl::Buffer> buf = staticMapAlloc.get()->allocBuffer(output_size);
                        if (buf != nullptr) {
                            cl_int mapErr = CL_SUCCESS;
                            void* dstPtr = queue.enqueueMapBuffer(*buf.get(), CL_TRUE, mapFlags, 0, output_size,
                                                                  nullptr, nullptr, &mapErr);
                            if (dstPtr != nullptr && mapErr == CL_SUCCESS) {
                                repackWeight(reinterpret_cast<uint8_t*>(dstPtr), srcBytes, mResource->mOutputChannel,
                                             0);
                                queue.enqueueUnmapMemObject(*buf.get(), dstPtr);
                                mResource->mKernelBuffer = std::move(buf);
                                return;
                            }
                            staticMapAlloc->recycle(buf.get(), true);
                        }
                        MNN_ERROR("set1x1WeightLowMemory: mmap Buffer alloc/map failed\n");
                        staticMapAlloc->setRemove(true);
                        mValid = false;
                        return;
                    } else {
                        auto& ctx = mOpenCLBackend->getOpenCLRuntime()->context();
                        cl_int bufErr = CL_SUCCESS;
                        std::shared_ptr<cl::Buffer> buf(new cl::Buffer(
                            ctx, CL_MEM_READ_WRITE, static_cast<cl::size_type>(output_size), nullptr, &bufErr));
                        if (bufErr == CL_SUCCESS && buf != nullptr) {
                            const size_t h = UP_DIV(mResource->mOutputChannel, PACK_COUT);
                            const size_t rowBytes = output_size / h;
                            const size_t maxChunkH =
                                std::max<size_t>(1, std::min<size_t>(h, kMaxChunkBytes / rowBytes));
                            const size_t maxChunkBytes = maxChunkH * rowBytes;
                            cl_int stgErr = CL_SUCCESS;
                            cl::Buffer stagingBuf(ctx,
                                                  static_cast<cl_mem_flags>(CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR),
                                                  static_cast<cl::size_type>(maxChunkBytes), nullptr, &stgErr);
                            if (stgErr == CL_SUCCESS) {
                                bool uploadOk = true;
                                for (size_t y0 = 0; y0 < h; y0 += maxChunkH) {
                                    const size_t chunkH = std::min<size_t>(maxChunkH, h - y0);
                                    const size_t chunkBytes = chunkH * rowBytes;
                                    const int ocStart = static_cast<int>(y0 * PACK_COUT);
                                    const int chunkOc = std::min<int>(static_cast<int>(chunkH * PACK_COUT),
                                                                      mResource->mOutputChannel - ocStart);
                                    cl_int mapErr = CL_SUCCESS;
                                    void* stgPtr = queue.enqueueMapBuffer(stagingBuf, CL_TRUE, mapFlags, 0, chunkBytes,
                                                                          nullptr, nullptr, &mapErr);
                                    if (stgPtr == nullptr || mapErr != CL_SUCCESS) {
                                        uploadOk = false;
                                        break;
                                    }
                                    repackWeight(reinterpret_cast<uint8_t*>(stgPtr),
                                                 srcBytes + static_cast<size_t>(ocStart) * srcRowBytes, chunkOc,
                                                 rowBytes);
                                    queue.enqueueUnmapMemObject(stagingBuf, stgPtr);
                                    cl::Event copyEvent;
                                    cl_int copyErr = queue.enqueueCopyBuffer(stagingBuf, *buf.get(), 0, y0 * rowBytes,
                                                                             chunkBytes, nullptr, &copyEvent);
                                    if (copyErr != CL_SUCCESS) {
                                        uploadOk = false;
                                        break;
                                    }
                                    copyEvent.wait();
                                }
                                if (uploadOk) {
                                    mResource->mKernelBuffer = std::move(buf);
                                    return;
                                }
                            }
                        }
                    }
                }
                mResource->mUseImage = false;
            }
        }
        cl::Buffer filterBufferCL(mOpenCLBackend->getOpenCLRuntime()->context(),
                                  CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, staging_size);
        void* mapPtr = mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
            filterBufferCL, true, CL_MAP_WRITE, 0, staging_size, nullptr, nullptr, &res);
        if (mapPtr != nullptr && res == CL_SUCCESS) {
            if (preAllocGpuMem && quanCommon == nullptr) {
                quanCommon = getInfoFromOpLowMemory(mapPtr);
                if (mValid == false) {
                    mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(filterBufferCL, mapPtr);
                    return;
                }
                // For 2/3bit forceQuant, ConvolutionCommon::load keeps the blob in a separate
                // allocation (mFilterDataPtr) instead of writing into mapPtr. Copy it now.
                if (mResource->mNumQuantBit == 2 || mResource->mNumQuantBit == 3) {
                    if (mFilterDataPtr == nullptr) {
                        mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(filterBufferCL,
                                                                                                 mapPtr);
                        mValid = false;
                        return;
                    }
                    ::memcpy(mapPtr, mFilterDataPtr, cpy_size);
                }
            } else {
                if (mFilterDataPtr == nullptr ||
                    (quanCommon != nullptr && static_cast<size_t>(quanCommon->weight.size()) < cpy_size)) {
                    MNN_ERROR("set1x1WeightLowMemory: invalid fallback weight ptr/size\n");
                    mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(filterBufferCL, mapPtr);
                    mValid = false;
                    return;
                }
                ::memcpy(mapPtr, mFilterDataPtr, cpy_size);
            }
        } else {
            MNN_ERROR("set1x1WeightLowMemory: Map error ptrCL == nullptr \n");
            mValid = false;
            return;
        }
        mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(filterBufferCL, mapPtr);
        // Use Image load weights (only for 4bit/8bit; 2/3bit stick to buffer)
        if (mResource->mNumQuantBit == 4 || mResource->mNumQuantBit == 8) {
            if (UP_DIV(mResource->mInputChannel, actual_packCin) <= 16384 &&
                ROUND_UP(mResource->mOutputChannel, PACK_COUT) <= 16384) {
                mResource->mUseImage = true;
            }
        }
        auto staticMapAlloc = mOpenCLBackend->getStaticAllocatorMMap();
        if (mResource->mUseImage) {
            size_t w = UP_DIV(mResource->mInputChannel, actual_packCin);
            size_t h = UP_DIV(mResource->mOutputChannel, PACK_COUT);
            if (mOpenCLBackend->getRuntime()->hint().useCachedMmap && staticMapAlloc != nullptr) {
                mResource->mKernelImage = staticMapAlloc.get()->allocImage(w, h, CL_SIGNED_INT32);
            } else {
                mResource->mKernelImage.reset(
                    new cl::Image2D(mOpenCLBackend->getOpenCLRuntime()->context(), CL_MEM_READ_WRITE,
                                    cl::ImageFormat(CL_RGBA, CL_SIGNED_INT32), w, h, 0, nullptr, &res));
            }
            if (nullptr == mResource->mKernelImage.get() || res != CL_SUCCESS) {
                MNN_ERROR("Alloc Image %d x %d error, code:%d \n", (int)w, (int)h, (int)res);
                mValid = false;
                return;
            }
        } else {
            if (mOpenCLBackend->getRuntime()->hint().useCachedMmap && staticMapAlloc != nullptr) {
                mResource->mKernelBuffer = staticMapAlloc.get()->allocBuffer(output_size);
            } else {
                mResource->mKernelBuffer.reset(new cl::Buffer(mOpenCLBackend->getOpenCLRuntime()->context(),
                                                              CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, output_size));
            }
            OPENCL_CHECK_PTR_CTOR(mResource->mKernelBuffer);
        }
        OPENCL_CHECK_ALLOC_CTOR(convertToQuantWeight1x1Buffer(filterBufferCL));
    } else {
        if (preAllocGpuMem) {
            getInfoFromOpLowMemory(nullptr);
            if (mValid == false) {
                return;
            }
        }
        // Use Image load weights (only for 4bit/8bit; 2/3bit stick to buffer)
        if (mResource->mNumQuantBit == 4 || mResource->mNumQuantBit == 8) {
            if (UP_DIV(mResource->mInputChannel, actual_packCin) <= 16384 &&
                ROUND_UP(mResource->mOutputChannel, PACK_COUT) <= 16384) {
                mResource->mUseImage = true;
            }
        }
        auto staticMapAlloc = mOpenCLBackend->getStaticAllocatorMMap();
        if (mResource->mUseImage) {
            size_t w = UP_DIV(mResource->mInputChannel, actual_packCin);
            size_t h = UP_DIV(mResource->mOutputChannel, PACK_COUT);
            if (mOpenCLBackend->getRuntime()->hint().useCachedMmap && staticMapAlloc != nullptr) {
                mResource->mKernelImage = staticMapAlloc.get()->allocImage(w, h, CL_SIGNED_INT32);
            } else {
                mResource->mKernelImage.reset(
                    new cl::Image2D(mOpenCLBackend->getOpenCLRuntime()->context(), CL_MEM_READ_WRITE,
                                    cl::ImageFormat(CL_RGBA, CL_SIGNED_INT32), w, h, 0, nullptr, &res));
            }
            if (nullptr == mResource->mKernelImage.get() || res != CL_SUCCESS) {
                MNN_ERROR("Alloc Image %d x %d error, code:%d \n", (int)w, (int)h, (int)res);
                mValid = false;
                return;
            }
        } else {
            if (mOpenCLBackend->getRuntime()->hint().useCachedMmap && staticMapAlloc != nullptr) {
                mResource->mKernelBuffer = staticMapAlloc.get()->allocBuffer(output_size);
            } else {
                mResource->mKernelBuffer.reset(new cl::Buffer(mOpenCLBackend->getOpenCLRuntime()->context(),
                                                              CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, output_size));
            }
            OPENCL_CHECK_PTR_CTOR(mResource->mKernelBuffer);
        }
    }
}
// set mFilter for the general kernels
void ConvBufLowMemoryExecution::setGeneralWeightLowMemory() {
    bool preAllocGpuMem = mResource->mInputChannel != 0 && mResource->mConv2dParams->quanParameter();
    std::shared_ptr<ConvolutionCommon::Int8Common> quanCommon;
    if (preAllocGpuMem) {
        mResource->mNumQuantBit = mResource->mConv2dParams->quanParameter()->aMaxOrBits();
        if (mResource->mNumQuantBit == 0) {
            // support old model for external weight file with int4/int8 quant
            mResource->mNumQuantBit = ConvolutionCommon::getQuantBitFromExternalFile(mOp);
        }
        mResource->mNumQuantBit = storageBits(mResource->mNumQuantBit);
    } else {
        quanCommon = getInfoFromOpLowMemory(nullptr);
        if (mValid == false) {
            return;
        }
    }

    if (mOpenCLBackend->getRuntime()->hint().useCachedMmap <= 1) {
        std::shared_ptr<Tensor> filterBuffer(
            Tensor::createDevice<float>({ROUND_UP(mResource->mOutputChannel, 4), mResource->mInputChannel,
                                         mResource->mKernelWidth, mResource->mKernelHeight}));
        size_t buffer_size = filterBuffer->usize() / sizeof(float);
        size_t cpy_size =
            mResource->mOutputChannel * mResource->mInputChannel * mResource->mKernelWidth * mResource->mKernelHeight;
        if (mResource->mNumQuantBit == 4) {
            buffer_size /= 2;
            cpy_size = UP_DIV(cpy_size, 2);
        }
        cl::Buffer filterBufferCL(mOpenCLBackend->getOpenCLRuntime()->context(),
                                  CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, buffer_size);
        filterBuffer->buffer().device = (uint64_t)(&filterBufferCL);
        // map and pack data from filterDataPtr
        cl_int res;
        auto ptrCL = mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
            filterBufferCL, true, CL_MAP_WRITE, 0, buffer_size, nullptr, nullptr, &res);
        if (ptrCL != nullptr && res == CL_SUCCESS) {
            if (preAllocGpuMem) {
                getInfoFromOpLowMemory(ptrCL);
                if (mValid == false) {
                    return;
                }
            } else {
                ::memcpy(ptrCL, mFilterDataPtr, cpy_size);
            }
        } else {
            MNN_ERROR("setGeneralWeightLowMemory: Map error ptrCL == nullptr \n");
            mValid = false;
            return;
        }
        mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(filterBufferCL, ptrCL);
        if (mResource->mNumQuantBit == 8) {
            // ROUND_UP(IC, 4), UP_DIV(OC, 4) * mKernelWidth * mKernelHeight
            mResource->mFilter.reset(Tensor::createDevice<int8_t>(
                {1, UP_DIV(mResource->mOutputChannel, 4) * mResource->mKernelWidth * mResource->mKernelHeight, 1,
                 4 * ROUND_UP(mResource->mInputChannel, 4)}));
            if (!(mOpenCLBackend->onAcquireBuffer(mResource->mFilter.get(), Backend::STATIC))) {
                mValid = false;
                return;
            }
        } else if (mResource->mNumQuantBit == 4) {
            // ROUND_UP(IC, 4), UP_DIV(OC, 4) * mKernelWidth * mKernelHeight
            // For int4 case, data stored in mFilter should be uint8_t,
            // while "Tensor::createDevice<uint8_t>" occupies more memory than "Tensor::createDevice<int8_t>".
            // Therefore, we use "Tensor::createDevice<int8_t>" currently, leaving "Tensor::createDevice<uint8_t>" to be
            // supported.
            mResource->mFilter.reset(Tensor::createDevice<int8_t>(
                {1, UP_DIV(mResource->mOutputChannel, 4) * mResource->mKernelWidth * mResource->mKernelHeight, 1,
                 2 * ROUND_UP(mResource->mInputChannel, 4)}));
            if (!(mOpenCLBackend->onAcquireBuffer(mResource->mFilter.get(), Backend::STATIC))) {
                mValid = false;
                return;
            }
        }
        // convert to NC4HW4
        MNN::OpenCL::BufferConvertor bufferConvertor{mOpenCLBackend->getOpenCLRuntime()};
        bufferConvertor.convertToNC4HW4Buffer(filterBuffer.get(), MNN::OpenCL::CONV2D_FILTER, mResource->mFilter.get(),
                                              mOpenCLBackend->getPrecision(), false, true, true,
                                              mResource->mNumQuantBit);
    } else {
        if (preAllocGpuMem) {
            getInfoFromOpLowMemory(nullptr);
            if (mValid == false) {
                return;
            }
        }
        if (mResource->mNumQuantBit == 8) {
            // ROUND_UP(IC, 4), UP_DIV(OC, 4) * mKernelWidth * mKernelHeight
            mResource->mFilter.reset(Tensor::createDevice<int8_t>(
                {1, UP_DIV(mResource->mOutputChannel, 4) * mResource->mKernelWidth * mResource->mKernelHeight, 1,
                 4 * ROUND_UP(mResource->mInputChannel, 4)}));
            if (!(mOpenCLBackend->onAcquireBuffer(mResource->mFilter.get(), Backend::STATIC))) {
                mValid = false;
                return;
            }
        } else if (mResource->mNumQuantBit == 4) {
            // ROUND_UP(IC, 4), UP_DIV(OC, 4) * mKernelWidth * mKernelHeight
            // For int4 case, data stored in mFilter should be uint8_t,
            // while "Tensor::createDevice<uint8_t>" occupies more memory than "Tensor::createDevice<int8_t>".
            // Therefore, we use "Tensor::createDevice<int8_t>" currently, leaving "Tensor::createDevice<uint8_t>" to be
            // supported.
            mResource->mFilter.reset(Tensor::createDevice<int8_t>(
                {1, UP_DIV(mResource->mOutputChannel, 4) * mResource->mKernelWidth * mResource->mKernelHeight, 1,
                 2 * ROUND_UP(mResource->mInputChannel, 4)}));
            if (!(mOpenCLBackend->onAcquireBuffer(mResource->mFilter.get(), Backend::STATIC))) {
                mValid = false;
                return;
            }
        }
    }
}

// Keep prebuild, tuning and dispatch in sync. Return a tuning suffix because
// the local work size cache does not include the kernel build options.
static const char* configureConv3x3Window(std::set<std::string>& options, const ConvBufResource& resource,
                                          OpenCLBackend* backend, int itemC, int outputWidth) {
    if (itemC != 8 || resource.mKernelWidth != 3 || resource.mKernelHeight != 3 ||
        resource.mStrides[0] != 1 || resource.mStrides[1] != 1 ||
        resource.mDilations[0] != 1 || resource.mDilations[1] != 1) {
        return "";
    }
    // The window was benchmarked only on Adreno 740 with FP16 arithmetic.
    // For Adreno, the runtime caches the last 14 characters of CL_DEVICE_VERSION.
    auto* runtime = backend->getOpenCLRuntime();
    if (runtime->getGpuType() != GpuType::ADRENO || runtime->getDeviceInfo() != "Adreno(TM) 740" ||
        backend->getPrecision() != BackendConfig::Precision_Low || outputWidth < 32) {
        return "";
    }
    options.emplace("-DCONV_3X3_S1");
    if (resource.mBlockSize == 1) {
        options.emplace("-DSINGLE_QUANT_BLOCK");
        return "_window_single";
    }
    return "_window";
}

// select the fastest kernel for the general cases by tuning
void ConvBufLowMemoryExecution::tuneGeneralCaseLowMemory(Tensor* input, Tensor* output) {
    mUnits.resize(1);
    auto& unit = mUnits[0];
    std::vector<int> inputShape = tensorShapeFormat(input);
    std::vector<int> outputShape = tensorShapeFormat(output);
    const int batch = outputShape.at(0);
    const int height = outputShape.at(1);
    const int width = outputShape.at(2);
    const int outChannel = outputShape.at(3);
    const int inputHeight = inputShape.at(1);
    const int inputWidth = inputShape.at(2);
    const int inputChannels = inputShape.at(3);
    const int inputChannelBlocks = UP_DIV(inputChannels, 4);
    const int blockDim = mResource->mInputChannel / mResource->mBlockSize;
    std::string info = std::to_string(inputChannels) + "_" + std::to_string(outChannel) + "_" +
                       std::to_string(mResource->mKernelHeight) + "_" + std::to_string(mResource->mKernelWidth) + "_" +
                       std::to_string(mResource->mStrides[0]) + "_" + std::to_string(mResource->mStrides[1]) + "_" +
                       std::to_string(mResource->mDilations[0]) + "_" + std::to_string(mResource->mDilations[1]);
    int inputImageShape[2] = {inputHeight, inputWidth};
    int outputImageShape[2] = {height, width};
    int kernelShape[2] = {mResource->mKernelHeight, mResource->mKernelWidth};
    int strideShape[2] = {mResource->mStrides[0], mResource->mStrides[1]};
    int paddingShape[2] = {mPaddings[0], mPaddings[1]};
    int dilationShape[2] = {mResource->mDilations[0], mResource->mDilations[1]};
    // {"conv_2d_c4h1w2", "conv_2d_c4h1w1", "conv_2d_c8h1w1", "conv_2d_c4h1w4", "conv_2d_c8h2w1", "conv_2d_c4h4w1"};
    const int total_kernel = 4;
    std::string kernelName[total_kernel] = {"conv_2d_int_c4h1w1", "conv_2d_int_c4h1w2", "conv_2d_int_c4h1w4",
                                            "conv_2d_int_c8h1w4"};
    int itemC[total_kernel] = {4, 4, 4, 8};
    int itemH[total_kernel] = {1, 1, 1, 1};
    int itemW[total_kernel] = {1, 2, 4, 4};
    int actual_kernel = total_kernel;
    std::shared_ptr<KernelWrap> kernel[total_kernel];
    std::vector<uint32_t> globalWorkSize[total_kernel];
    std::vector<uint32_t> localWorkSize[total_kernel];
    std::pair<int, int> min_cost(INT_MAX, 0); //(min_time, min_index)
    int firstBuilt = -1;
    mLocalWorkSize = {0, 0};
    // MNN_PRINT("Checking kernel %d.\n", knlCheck);
    for (int knl_idx = 0; knl_idx < actual_kernel; knl_idx++) {
        auto buildOption = mResource->mBuildOptions;
        const auto suffix = configureConv3x3Window(buildOption, *mResource, mOpenCLBackend, itemC[knl_idx], width);
        if (itemC[knl_idx] == 8 && outputShape.at(3) % itemC[knl_idx] > 0 && outputShape.at(3) % itemC[knl_idx] <= 4) {
            buildOption.emplace("-DCHANNEL_BOUNDARY_PROTECT");
        }
        if ((outputShape.at(2) % itemW[knl_idx]) != 0 || (outputShape.at(1) % itemH[knl_idx]) != 0) {
            buildOption.emplace("-DBLOCK_LEAVE");
        }
        if (inputChannels % 4 != 0) {
            buildOption.emplace("-DINPUT_CHANNEL_BOUNDARY_PROTECT");
        }
        kernel[knl_idx] = mOpenCLBackend->getOpenCLRuntime()->buildKernel("conv_2d_int_buf", kernelName[knl_idx],
                                                                          buildOption, mOpenCLBackend->getPrecision());
        if (nullptr == kernel[knl_idx]) {
            MNN_ERROR("OpenCL tuning candidate %s build failed, skip\n", kernelName[knl_idx].c_str());
            continue;
        }
        if (firstBuilt < 0) {
            firstBuilt = knl_idx;
        }
        uint32_t maxWorkGroupSize =
            static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(kernel[knl_idx]));

        globalWorkSize[knl_idx] = {
            static_cast<uint32_t>(UP_DIV(outputShape.at(3), itemC[knl_idx]) *
                                  UP_DIV(outputShape.at(2), itemW[knl_idx])),
            static_cast<uint32_t>(outputShape.at(0) * UP_DIV(outputShape.at(1), itemH[knl_idx]))};
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= kernel[knl_idx]->get().setArg(idx++, globalWorkSize[knl_idx][0]);
        ret |= kernel[knl_idx]->get().setArg(idx++, globalWorkSize[knl_idx][1]);
        ret |= kernel[knl_idx]->get().setArg(idx++, openCLBuffer(input));
        ret |= kernel[knl_idx]->get().setArg(idx++, openCLBuffer(mResource->mFilter.get()));
        ret |= kernel[knl_idx]->get().setArg(idx++, *mResource->mDequantScaleOffsetBuffer.get());
        ret |= kernel[knl_idx]->get().setArg(idx++, openCLBuffer(mResource->mBias.get()));
        ret |= kernel[knl_idx]->get().setArg(idx++, openCLBuffer(output));
        ret |= kernel[knl_idx]->get().setArg(idx++, sizeof(inputImageShape), inputImageShape);
        ret |= kernel[knl_idx]->get().setArg(idx++, inputChannels);
        ret |= kernel[knl_idx]->get().setArg(idx++, inputChannelBlocks);
        ret |= kernel[knl_idx]->get().setArg(idx++, batch);
        ret |= kernel[knl_idx]->get().setArg(idx++, sizeof(outputImageShape), outputImageShape);
        ret |= kernel[knl_idx]->get().setArg(idx++, sizeof(kernelShape), kernelShape);
        ret |= kernel[knl_idx]->get().setArg(idx++, sizeof(strideShape), strideShape);
        ret |= kernel[knl_idx]->get().setArg(idx++, sizeof(paddingShape), paddingShape);
        ret |= kernel[knl_idx]->get().setArg(idx++, sizeof(dilationShape), dilationShape);
        ret |= kernel[knl_idx]->get().setArg(idx++, UP_DIV(width, itemW[knl_idx]));
        ret |= kernel[knl_idx]->get().setArg(idx++, UP_DIV(outChannel, 4));
        ret |= kernel[knl_idx]->get().setArg(idx++, UP_DIV(height, itemH[knl_idx]));
        ret |= kernel[knl_idx]->get().setArg(idx++, blockDim);
        ret |= kernel[knl_idx]->get().setArg(idx++, static_cast<float>(mResource->mCoef));
        MNN_CHECK_CL_SUCCESS(ret, "setArg ConvBufLowMemory Kernel Select");
        std::pair<std::vector<uint32_t>, uint32_t> retTune;
        retTune = localWS2DDefault(globalWorkSize[knl_idx], maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(),
                                   kernelName[knl_idx] + info + suffix, kernel[knl_idx], mOpenCLBackend->getCLTuneLevel(),
                                   "conv_2d_int_buf");
        if (min_cost.first > retTune.second) {
            min_cost.first = retTune.second;
            min_cost.second = knl_idx;
            mLocalWorkSize = {retTune.first[0], retTune.first[1]};
        }
    }
    if (firstBuilt < 0) {
        MNN_ERROR("ConvBufLowMemoryExecution: all tuning candidates failed to build\n");
        mTuneError = NOT_SUPPORT;
        return;
    }
    int min_index = min_cost.second;
    if (nullptr == kernel[min_index]) {
        min_index = firstBuilt;
    }
    mGlobalWorkSize = {globalWorkSize[min_index][0], globalWorkSize[min_index][1]};

    auto buildOption = mResource->mBuildOptions;
    configureConv3x3Window(buildOption, *mResource, mOpenCLBackend, itemC[min_index], width);
    if (itemC[min_index] == 8 && outputShape.at(3) % itemC[min_index] > 0 &&
        outputShape.at(3) % itemC[min_index] <= 4) {
        buildOption.emplace("-DCHANNEL_BOUNDARY_PROTECT");
    }
    if ((outputShape.at(2) % itemW[min_index]) != 0 || (outputShape.at(1) % itemH[min_index]) != 0) {
        buildOption.emplace("-DBLOCK_LEAVE");
    }
    if (inputChannels % 4 != 0) {
        buildOption.emplace("-DINPUT_CHANNEL_BOUNDARY_PROTECT");
    }
    unit.kernel = mOpenCLBackend->getOpenCLRuntime()->buildKernel("conv_2d_int_buf", kernelName[min_index], buildOption,
                                                                  mOpenCLBackend->getPrecision());
    if (nullptr == unit.kernel) {
        mTuneError = NOT_SUPPORT;
        return;
    }

    uint32_t idx = 0;
    cl_int ret = CL_SUCCESS;
    ret |= unit.kernel->get().setArg(idx++, mGlobalWorkSize[0]);
    ret |= unit.kernel->get().setArg(idx++, mGlobalWorkSize[1]);
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(input));
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mResource->mFilter.get()));
    ret |= unit.kernel->get().setArg(idx++, *mResource->mDequantScaleOffsetBuffer.get());
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mResource->mBias.get()));
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(output));
    ret |= unit.kernel->get().setArg(idx++, sizeof(inputImageShape), inputImageShape);
    ret |= unit.kernel->get().setArg(idx++, inputChannels);
    ret |= unit.kernel->get().setArg(idx++, inputChannelBlocks);
    ret |= unit.kernel->get().setArg(idx++, batch);
    ret |= unit.kernel->get().setArg(idx++, sizeof(outputImageShape), outputImageShape);
    ret |= unit.kernel->get().setArg(idx++, sizeof(kernelShape), kernelShape);
    ret |= unit.kernel->get().setArg(idx++, sizeof(strideShape), strideShape);
    ret |= unit.kernel->get().setArg(idx++, sizeof(paddingShape), paddingShape);
    ret |= unit.kernel->get().setArg(idx++, sizeof(dilationShape), dilationShape);
    ret |= unit.kernel->get().setArg(idx++, UP_DIV(width, itemW[min_index]));
    ret |= unit.kernel->get().setArg(idx++, UP_DIV(outChannel, 4));
    ret |= unit.kernel->get().setArg(idx++, UP_DIV(height, itemH[min_index]));
    ret |= unit.kernel->get().setArg(idx++, blockDim);
    ret |= unit.kernel->get().setArg(idx++, static_cast<float>(mResource->mCoef));
    MNN_CHECK_CL_SUCCESS(ret, "setArg ConvBufLowMemory");
    mOpenCLBackend->recordKernel2d(unit.kernel, mGlobalWorkSize, mLocalWorkSize);
    unit.globalWorkSize = {mGlobalWorkSize[0], mGlobalWorkSize[1]};
    unit.localWorkSize = {mLocalWorkSize[0], mLocalWorkSize[1]};
    return;
}

// weight inverse quantization, use xgemm opt
void ConvBufLowMemoryExecution::useFPWeightGemmLowMemory(Tensor* input, Tensor* output) {
    mUnits.resize(3);
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    std::vector<int> inputShape = tensorShapeFormat(input);
    std::vector<int> outputShape = tensorShapeFormat(output);
    int channelPack = 2;
    if (mResource->mNumQuantBit == 4 || mResource->mNumQuantBit == 3 || mResource->mNumQuantBit == 2) {
        channelPack = 4;
    }
    auto gemmShape = getFPWeightGemmShape(inputShape, outputShape, mResource->mInputChannel, mResource->mOutputChannel);
    int area = gemmShape.area;
    int M = gemmShape.m;
    int N = gemmShape.n;
    int K = gemmShape.k;
    int alignM = gemmShape.alignM;
    int alignN = gemmShape.alignN;
    int alignK = gemmShape.alignK;
    int blockDim = mResource->mInputChannel / mResource->mBlockSize;

    // alloc temp bufer
    mConvGemmWeightTensor.reset(Tensor::createDevice<float>({alignN * alignK}));
    mConvGemmInpTensor.reset(Tensor::createDevice<float>({alignK * alignM}));
    mConvGemmOutTensor.reset(Tensor::createDevice<float>({alignN * alignM}));
    auto releaseGemmBufs = [this]() {
        mOpenCLBackend->onReleaseBuffer(mConvGemmWeightTensor.get(), Backend::DYNAMIC);
        mOpenCLBackend->onReleaseBuffer(mConvGemmOutTensor.get(), Backend::DYNAMIC);
        mOpenCLBackend->onReleaseBuffer(mConvGemmInpTensor.get(), Backend::DYNAMIC);
    };
    if (!mOpenCLBackend->onAcquireBuffer(mConvGemmWeightTensor.get(), Backend::DYNAMIC) ||
        !mOpenCLBackend->onAcquireBuffer(mConvGemmOutTensor.get(), Backend::DYNAMIC) ||
        !mOpenCLBackend->onAcquireBuffer(mConvGemmInpTensor.get(), Backend::DYNAMIC)) {
        releaseGemmBufs();
        mTuneError = OUT_OF_MEMORY;
        return;
    }

    // weight inverse quantization and rearrange
    {
        auto& unit = mUnits[0];
        int outputChannelAlign = ROUND_UP(mResource->mOutputChannel, alignN);
        int outputChannel4Align = ROUND_UP(mResource->mOutputChannel, 4);
        int inputChannel4Align = ROUND_UP(mResource->mInputChannel, 4);
        std::set<std::string> buildOption = mResource->mBuildOptions;
        if (mResource->mUseImage) {
            buildOption.emplace("-DUSE_IMAGE");
        }
        mGlobalWorkSize = {static_cast<uint32_t>(UP_DIV(mResource->mInputChannel, channelPack)),
                           static_cast<uint32_t>(UP_DIV(mResource->mOutputChannel, 8))};
        unit.kernel = runtime->buildKernel("gemm_conv1x1_inverse_quant_buf", "inverse_quant_weight", buildOption,
                                           mOpenCLBackend->getPrecision());
        if (nullptr == unit.kernel) {
            mTuneError = NOT_SUPPORT;
            releaseGemmBufs();
            return;
        }
        uint32_t maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(unit.kernel));
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= unit.kernel->get().setArg(idx++, mGlobalWorkSize[0]);
        ret |= unit.kernel->get().setArg(idx++, mGlobalWorkSize[1]);
        if (mResource->mUseImage) {
            ret |= unit.kernel->get().setArg(idx++, *mResource->mKernelImage.get());
        } else {
            ret |= unit.kernel->get().setArg(idx++, *mResource->mKernelBuffer.get());
        }
        ret |= unit.kernel->get().setArg(idx++, *mResource->mDequantScaleOffsetBuffer.get());
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mConvGemmWeightTensor.get()));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mResource->mInputChannel));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(inputChannel4Align));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(outputChannelAlign));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(outputChannel4Align));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(blockDim));
        ret |= unit.kernel->get().setArg(idx++, static_cast<float>(mResource->mCoef));
        MNN_CHECK_CL_SUCCESS(ret, "setArg inverse_quant_weight");

        mLocalWorkSize =
            localWS2DDefault(mGlobalWorkSize, maxWorkGroupSize, runtime, "inverse_quant_weight", unit.kernel,
                             mOpenCLBackend->getCLTuneLevel(), "gemm_conv1x1_inverse_quant_buf",
                             inverseQuantWeightLwsShortlist(runtime->getGpuType()))
                .first;
        mOpenCLBackend->recordKernel2d(unit.kernel, mGlobalWorkSize, mLocalWorkSize);
        unit.globalWorkSize = {mGlobalWorkSize[0], mGlobalWorkSize[1]};
        unit.localWorkSize = {mLocalWorkSize[0], mLocalWorkSize[1]};
    }

    // rearange input
    {
        auto& unit = mUnits[1];
        std::set<std::string> buildOptions = mResource->mBuildOptions;

        int m_pack = 4;
        mGlobalWorkSize = {static_cast<uint32_t>(alignM / m_pack), static_cast<uint32_t>(alignK / 4)};
        unit.kernel = mOpenCLBackend->getOpenCLRuntime()->buildKernel("gemm_buf", "transpose_pad", buildOptions,
                                                                      mOpenCLBackend->getPrecision());
        if (nullptr == unit.kernel) {
            mTuneError = NOT_SUPPORT;
            releaseGemmBufs();
            return;
        }
        uint32_t maxWorkGroupSize =
            static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(unit.kernel));

        int offset = 0;
        int idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mGlobalWorkSize[0]));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mGlobalWorkSize[1]));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(alignM));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(alignK));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(M));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(K));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(area));
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(input));
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mConvGemmInpTensor.get()));
        MNN_CHECK_CL_SUCCESS(ret, "setArg transpose_pad");
        mLocalWorkSize = localWS2DDefault(mGlobalWorkSize, maxWorkGroupSize, runtime, "transpose_pad", unit.kernel,
                                          mOpenCLBackend->getCLTuneLevel(), "gemm_buf",
                                          gemmTransposePadLwsShortlist(runtime->getGpuType()))
                             .first;

        mOpenCLBackend->recordKernel2d(unit.kernel, mGlobalWorkSize, mLocalWorkSize);
        unit.globalWorkSize = {mGlobalWorkSize[0], mGlobalWorkSize[1]};
        unit.localWorkSize = {mLocalWorkSize[0], mLocalWorkSize[1]};
    }

    // call gemm strassen
    {
        mStrassenComputor.reset(new StrassenMatrixComputor(backend(), 3));
        auto strassenRes = mStrassenComputor->onEncode(
            alignM, alignK, alignN, alignM, alignN, alignN, openCLBuffer(mConvGemmInpTensor.get()),
            openCLBuffer(mConvGemmWeightTensor.get()), openCLBuffer(mConvGemmOutTensor.get()), false,
            openCLBuffer(mResource->mBias.get()));
        if (NO_ERROR != strassenRes) {
            mTuneError = strassenRes;
            releaseGemmBufs();
            return;
        }
    }

    // call output transpose
    {
        auto& unit = mUnits[2];
        std::set<std::string> buildOptions = mResource->mBuildOptions;
        int pack_m = 1;
        if (M % 8 == 0) {
            pack_m = 8;
        } else if (M % 4 == 0) {
            pack_m = 4;
        }
        buildOptions.emplace("-DM_VEC=" + std::to_string(pack_m));
        unit.kernel = runtime->buildKernel("gemm_buf", "transpose_bias", buildOptions, mOpenCLBackend->getPrecision());
        if (nullptr == unit.kernel) {
            mTuneError = NOT_SUPPORT;
            releaseGemmBufs();
            return;
        }
        uint32_t maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(unit.kernel));

        mGlobalWorkSize = {static_cast<uint32_t>(UP_DIV(M, pack_m)), static_cast<uint32_t>(UP_DIV(N, 4))};

        int offset = 0;
        int idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mGlobalWorkSize[0]));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mGlobalWorkSize[1]));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(alignM));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(alignN));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(M));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(N));
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(area));
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mConvGemmOutTensor.get()));
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mResource->mBias.get()));
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(output));

        MNN_CHECK_CL_SUCCESS(ret, "setArg transpose_bias");
        mLocalWorkSize = localWS2DDefault(mGlobalWorkSize, maxWorkGroupSize, runtime, "transpose_bias", unit.kernel,
                                          mOpenCLBackend->getCLTuneLevel(), "gemm_buf",
                                          gemmTransposeBiasLwsShortlist(runtime->getGpuType()))
                             .first;
        mOpenCLBackend->recordKernel2d(unit.kernel, mGlobalWorkSize, mLocalWorkSize);
        unit.globalWorkSize = {mGlobalWorkSize[0], mGlobalWorkSize[1]};
        unit.localWorkSize = {mLocalWorkSize[0], mLocalWorkSize[1]};
    }
    mOpenCLBackend->onReleaseBuffer(mConvGemmWeightTensor.get(), Backend::DYNAMIC);
    mOpenCLBackend->onReleaseBuffer(mConvGemmInpTensor.get(), Backend::DYNAMIC);
    mOpenCLBackend->onReleaseBuffer(mConvGemmOutTensor.get(), Backend::DYNAMIC);

    return;
}
void ConvBufLowMemoryExecution::tuneGemvLowMemory(Tensor* input, Tensor* output) {
    mUnits.resize(1);
    auto& unit = mUnits[0];
    std::vector<int> inputShape = tensorShapeFormat(input);
    std::vector<int> outputShape = tensorShapeFormat(output);
    const int outChannel = outputShape.at(3);
    const int inputChannels = inputShape.at(3);
    const int batch = outputShape.at(0);
    const int height = outputShape.at(1);
    const int width = outputShape.at(2);
    const int inputChannelBlocks = UP_DIV(inputChannels, 4);
    const int outputChannelBlocks = UP_DIV(outChannel, 4);
    const int blockNum = mResource->mBlockSize;
    const int blockDim = mResource->mInputChannel / mResource->mBlockSize;
    bool useLocalMem = inputChannels >= 32;
    std::string info = std::to_string(inputChannels) + "_" + std::to_string(outChannel);
    std::set<std::string> buildOption = mResource->mBuildOptions;
    int inputChannelLeaves = 0;
    if (mResource->mNumQuantBit == 4 || mResource->mNumQuantBit == 3 || mResource->mNumQuantBit == 2) {
        inputChannelLeaves = useLocalMem ? (inputChannels % 4) : (blockDim % 4);
    } else {
        inputChannelLeaves = useLocalMem ? (inputChannels % 2) : (blockDim % 2);
    }
    if (outChannel % 8 != 0) {
        buildOption.emplace("-DOUTPUT_CHANNEL_LEAVES");
    }
    buildOption.emplace("-DINPUT_CHANNEL_LEAVES_NUM=" + std::to_string(inputChannelLeaves));
    if (mResource->mUseImage) {
        buildOption.emplace("-DUSE_IMAGE");
    }

    // Create image1d_buffer_t for input to leverage texture cache (int4 only)
    if (mResource->mNumQuantBit == 4) {
        auto runtime = mOpenCLBackend->getOpenCLRuntime();
        if (runtime->isClCreateImageAvailable()) {
            cl_int err = CL_SUCCESS;
            cl_image_format format;
            format.image_channel_order = CL_RGBA;
            format.image_channel_data_type = (mOpenCLBackend->fpBytes() == 2) ? CL_HALF_FLOAT : CL_FLOAT;

            cl_image_desc desc;
            memset(&desc, 0, sizeof(desc));
            desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            desc.image_width = input->elementSize() / 4;
            desc.buffer = openCLBuffer(input)();

            if (mInputImage1d != nullptr) {
                clReleaseMemObject(mInputImage1d);
                mInputImage1d = nullptr;
            }
            mInputImage1d = clCreateImage(runtime->context()(), CL_MEM_READ_ONLY, &format, &desc, nullptr, &err);
            if (err == CL_SUCCESS && mInputImage1d != nullptr) {
                buildOption.emplace("-DUSE_IMAGE1D_INPUT");
            } else {
                if (mInputImage1d != nullptr) {
                    clReleaseMemObject(mInputImage1d);
                }
                mInputImage1d = nullptr;
            }
        }
    }

    int local_size = useLocalMem ? 128 : 1;
    if (useLocalMem && mOpenCLBackend->getCLTuneLevel() != None && mOpenCLBackend->getCLTuneLevel() != Fast) {
        uint32_t min_time = UINT_MAX;
        const int candidates[] = {64, 128, 256};
        for (int ksize : candidates) {
            auto option = buildOption;
            option.emplace("-DWGS=" + std::to_string(ksize));
            auto kernel = mOpenCLBackend->getOpenCLRuntime()->buildKernel("gemv_conv1x1_buf", "gemv_conv_c8_buf",
                                                                          option, mOpenCLBackend->getPrecision());
            if (nullptr == kernel) {
                MNN_ERROR("OpenCL tuning candidate gemv_conv_c8_buf (WGS=%d) build failed, skip\n", ksize);
                continue;
            }
            uint32_t maxWorkGroupSize =
                static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(kernel));
            std::vector<uint32_t> gws = {static_cast<uint32_t>(ksize), static_cast<uint32_t>(UP_DIV(outChannel, 8))};
            std::vector<uint32_t> lws = {static_cast<uint32_t>(ksize), 1};
            uint32_t idx = 0;
            cl_int ret = CL_SUCCESS;
            ret |= kernel->get().setArg(idx++, static_cast<int>(gws[0]));
            ret |= kernel->get().setArg(idx++, static_cast<int>(gws[1]));
            ret |= kernel->get().setArg(idx++, static_cast<int>(gws[1]));
            if (mInputImage1d != nullptr) {
                ret |= kernel->get().setArg(idx++, sizeof(cl_mem), &mInputImage1d);
            } else {
                ret |= kernel->get().setArg(idx++, openCLBuffer(input));
            }
            if (mResource->mUseImage) {
                ret |= kernel->get().setArg(idx++, *mResource->mKernelImage.get());
            } else {
                ret |= kernel->get().setArg(idx++, *mResource->mKernelBuffer.get());
            }
            ret |= kernel->get().setArg(idx++, *mResource->mDequantScaleOffsetBuffer.get());
            ret |= kernel->get().setArg(idx++, openCLBuffer(mResource->mBias.get()));
            ret |= kernel->get().setArg(idx++, openCLBuffer(output));
            ret |= kernel->get().setArg(idx++, static_cast<int>(outputChannelBlocks));
            ret |= kernel->get().setArg(idx++, static_cast<int>(inputChannelBlocks));
            ret |= kernel->get().setArg(idx++, static_cast<int>(outputChannelBlocks));
            ret |= kernel->get().setArg(idx++, static_cast<int>(inputChannelBlocks));
            ret |= kernel->get().setArg(idx++, inputChannels);
            ret |= kernel->get().setArg(idx++, static_cast<int>(blockNum));
            ret |= kernel->get().setArg(idx++, static_cast<int>(blockDim));
            ret |= kernel->get().setArg(idx++, static_cast<float>(mResource->mCoef));
            MNN_CHECK_CL_SUCCESS(ret, "setArg gemv_conv_c8_buf Kernel Select");
            std::pair<std::vector<uint32_t>, uint32_t> retTune;
            auto cost_time = get2DUseLocalMemTime(gws, lws, mOpenCLBackend->getOpenCLRuntime(),
                                                  "gemv_conv_c8_buf" + info, kernel, "gemv_conv1x1_buf");
            if (min_time > cost_time) {
                local_size = ksize;
                min_time = cost_time;
            }
        }
    }

    buildOption.emplace("-DWGS=" + std::to_string(local_size));
    mGlobalWorkSize = {static_cast<uint32_t>(local_size), static_cast<uint32_t>(UP_DIV(outChannel, 8))};
    unit.kernel = mOpenCLBackend->getOpenCLRuntime()->buildKernel("gemv_conv1x1_buf", "gemv_conv_c8_buf", buildOption,
                                                                  mOpenCLBackend->getPrecision());
    if (nullptr == unit.kernel) {
        mTuneError = NOT_SUPPORT;
        return;
    }
    uint32_t maxWorkGroupSize =
        static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(unit.kernel));
    uint32_t idx = 0;
    cl_int ret = CL_SUCCESS;
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mGlobalWorkSize[0]));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mGlobalWorkSize[1]));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mGlobalWorkSize[1]));
    if (mInputImage1d != nullptr) {
        ret |= unit.kernel->get().setArg(idx++, sizeof(cl_mem), &mInputImage1d);
    } else {
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(input));
    }
    if (mResource->mUseImage) {
        ret |= unit.kernel->get().setArg(idx++, *mResource->mKernelImage.get());
    } else {
        ret |= unit.kernel->get().setArg(idx++, *mResource->mKernelBuffer.get());
    }
    ret |= unit.kernel->get().setArg(idx++, *mResource->mDequantScaleOffsetBuffer.get());
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mResource->mBias.get()));
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(output));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(outputChannelBlocks));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(inputChannelBlocks));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(outputChannelBlocks));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(inputChannelBlocks));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(inputChannels));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(blockNum));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(blockDim));
    ret |= unit.kernel->get().setArg(idx++, static_cast<float>(mResource->mCoef));
    MNN_CHECK_CL_SUCCESS(ret, "setArg gemv_conv_c8_buf");
    if (useLocalMem) {
        mLocalWorkSize = {static_cast<uint32_t>(local_size), 1};
    } else {
        mLocalWorkSize = localWS2DDefault(mGlobalWorkSize, maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(),
                                          "gemv_conv_c8_buf" + info, unit.kernel, mOpenCLBackend->getCLTuneLevel(),
                                          "gemv_conv1x1_buf")
                             .first;
    }
    mOpenCLBackend->recordKernel2d(unit.kernel, mGlobalWorkSize, mLocalWorkSize);
    unit.globalWorkSize = {mGlobalWorkSize[0], mGlobalWorkSize[1]};
    unit.localWorkSize = {mLocalWorkSize[0], mLocalWorkSize[1]};
    return;
}
void ConvBufLowMemoryExecution::tuneGemmLowMemory(Tensor* input, Tensor* output) {
    mUnits.resize(1);
    auto& unit = mUnits[0];
    std::vector<int> inputShape = tensorShapeFormat(input);
    std::vector<int> outputShape = tensorShapeFormat(output);
    const int outChannel = outputShape.at(3);
    const int inputChannels = inputShape.at(3);
    const int batch = outputShape.at(0);
    const int width_height = outputShape.at(1) * outputShape.at(2);
    const int inputChannelAlign = ROUND_UP(inputChannels, 4);
    const int outputChannelAlign = ROUND_UP(outChannel, 4);
    const int blockNum = mResource->mBlockSize;
    const int blockDim = mResource->mInputChannel / mResource->mBlockSize;

    int global_y = batch * width_height;
    std::string kernelName = "gemm_b4_c8";
    std::set<std::string> buildOption = mResource->mBuildOptions;
    int inputChannelLeaves = 0;
    int batchTile = 4;
    // Use b8 kernel for int4 when batch is large enough
    if (mResource->mNumQuantBit == 4 && global_y >= 32) {
        batchTile = 8;
        kernelName = "gemm_b8_c8";
    }
    int inputBatchLeaves = global_y % batchTile;
    if (mResource->mNumQuantBit == 4) {
        inputChannelLeaves = blockDim % 4;
        kernelName += "_int4_buf";
    } else {
        inputChannelLeaves = blockDim % 4;
        kernelName += "_int8_buf";
    }
    buildOption.emplace("-DINPUT_CHANNEL_LEAVES_NUM=" + std::to_string(inputChannelLeaves));
    buildOption.emplace("-DINPUT_BATCH_LEAVES_NUM=" + std::to_string(inputBatchLeaves));
    if (mResource->mUseImage) {
        buildOption.emplace("-DUSE_IMAGE");
    }
    std::string info = std::to_string(inputChannels) + "_" + std::to_string(outChannel);
    if (global_y <= 16) {
        mUnits.resize(3);
        int outputChannelAlign8 = ROUND_UP(outChannel, 8);
        mConvGemmInpTensor.reset(Tensor::createDevice<float>({inputChannelAlign * ROUND_UP(global_y, 4)}));
        mConvGemmOutTensor.reset(Tensor::createDevice<float>({outputChannelAlign8 * ROUND_UP(global_y, 4)}));
        bool acqIn = mOpenCLBackend->onAcquireBuffer(mConvGemmInpTensor.get(), Backend::DYNAMIC);
        bool acqOut = mOpenCLBackend->onAcquireBuffer(mConvGemmOutTensor.get(), Backend::DYNAMIC);
        mOpenCLBackend->onReleaseBuffer(mConvGemmInpTensor.get(), Backend::DYNAMIC);
        mOpenCLBackend->onReleaseBuffer(mConvGemmOutTensor.get(), Backend::DYNAMIC);
        if (!acqIn || !acqOut) {
            mTuneError = OUT_OF_MEMORY;
            return;
        }
        const std::set<std::string> layoutOptions;

        {
            // c4nhw4 -> nhwc
            auto& unit = mUnits[0];
            unit.kernel = mOpenCLBackend->getOpenCLRuntime()->buildKernel(
                "gemm_conv1x1_layout_buf", "gemm_c4nhw4_to_nhwc", layoutOptions, mOpenCLBackend->getPrecision());
            if (nullptr == unit.kernel) {
                mTuneError = NOT_SUPPORT;
                return;
            }
            uint32_t maxWorkGroupSize =
                static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(unit.kernel));

            mGlobalWorkSize = {static_cast<uint32_t>(UP_DIV(global_y, 4)),
                               static_cast<uint32_t>(UP_DIV(inputChannels, 4))};
            uint32_t idx = 0;
            cl_int ret = CL_SUCCESS;
            ret |= unit.kernel->get().setArg(idx++, mGlobalWorkSize[0]);
            ret |= unit.kernel->get().setArg(idx++, mGlobalWorkSize[1]);
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(input));
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mConvGemmInpTensor.get()));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(global_y));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(inputChannels));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(inputChannelAlign));
            MNN_CHECK_CL_SUCCESS(ret, "setArg gemm_c4nhw4_to_nhwc");
            mLocalWorkSize = localWS2DDefault(mGlobalWorkSize, maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(),
                                              "gemm_c4nhw4_to_nhwc", unit.kernel, mOpenCLBackend->getCLTuneLevel(),
                                              "gemm_conv1x1_layout_buf")
                                 .first;
            mOpenCLBackend->recordKernel2d(unit.kernel, mGlobalWorkSize, mLocalWorkSize);
            unit.globalWorkSize = {mGlobalWorkSize[0], mGlobalWorkSize[1]};
            unit.localWorkSize = {mLocalWorkSize[0], mLocalWorkSize[1]};
        }
        {
            const int inputChannelBlocks = UP_DIV(inputChannels, 4);
            const int outputChannelBlocks = UP_DIV(outChannel, 4);
            auto& unit = mUnits[1];
            std::set<std::string> buildOption = mResource->mBuildOptions;
            if (mResource->mUseImage) {
                buildOption.emplace("-DUSE_IMAGE");
            }
            buildOption.emplace("-DCOMPUTE_BATCH");

            int local_size = 64;
            if (mOpenCLBackend->getCLTuneLevel() != None && mOpenCLBackend->getCLTuneLevel() != Fast) {
                uint32_t min_time = UINT_MAX;
                const int candidates[] = {64, 128, 256};
                for (int ksize : candidates) {
                    auto option = buildOption;
                    option.emplace("-DWGS=" + std::to_string(ksize));
                    auto kernel = mOpenCLBackend->getOpenCLRuntime()->buildKernel(
                        "gemv_conv1x1_buf", "gemv_conv_c8_buf", option, mOpenCLBackend->getPrecision());
                    if (nullptr == kernel) {
                        MNN_ERROR("OpenCL tuning candidate gemv_conv_c8_buf (WGS=%d) build failed, skip\n", ksize);
                        continue;
                    }
                    uint32_t maxWorkGroupSize =
                        static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(kernel));
                    std::vector<uint32_t> gws = {static_cast<uint32_t>(ksize),
                                                 static_cast<uint32_t>(UP_DIV(outChannel, 8)),
                                                 static_cast<uint32_t>(UP_DIV(global_y, 4))};
                    std::vector<uint32_t> lws = {static_cast<uint32_t>(ksize), 1, 1};
                    uint32_t idx = 0;
                    cl_int ret = CL_SUCCESS;
                    ret |= kernel->get().setArg(idx++, static_cast<int>(gws[0]));
                    ret |= kernel->get().setArg(idx++, static_cast<int>(gws[1]));
                    ret |= kernel->get().setArg(idx++, static_cast<int>(gws[2]));
                    ret |= kernel->get().setArg(idx++, openCLBuffer(mConvGemmInpTensor.get()));
                    if (mResource->mUseImage) {
                        ret |= kernel->get().setArg(idx++, *mResource->mKernelImage.get());
                    } else {
                        ret |= kernel->get().setArg(idx++, *mResource->mKernelBuffer.get());
                    }
                    ret |= kernel->get().setArg(idx++, *mResource->mDequantScaleOffsetBuffer.get());
                    ret |= kernel->get().setArg(idx++, openCLBuffer(mResource->mBias.get()));
                    ret |= kernel->get().setArg(idx++, openCLBuffer(mConvGemmOutTensor.get()));
                    ret |= kernel->get().setArg(idx++, static_cast<int>(outputChannelAlign8));
                    ret |= kernel->get().setArg(idx++, static_cast<int>(inputChannelAlign));
                    ret |= kernel->get().setArg(idx++, static_cast<int>(outputChannelBlocks));
                    ret |= kernel->get().setArg(idx++, static_cast<int>(inputChannelBlocks));
                    ret |= kernel->get().setArg(idx++, inputChannels);
                    ret |= kernel->get().setArg(idx++, static_cast<int>(blockNum));
                    ret |= kernel->get().setArg(idx++, static_cast<int>(blockDim));
                    ret |= kernel->get().setArg(idx++, static_cast<float>(mResource->mCoef));
                    MNN_CHECK_CL_SUCCESS(ret, "setArg gemv_conv_c8_buf Kernel Select");
                    std::pair<std::vector<uint32_t>, uint32_t> retTune;
                    auto cost_time =
                        get2DUseLocalMemTime(gws, lws, mOpenCLBackend->getOpenCLRuntime(),
                                             "gemv_conv_c8_buf" + info + "_batch", kernel, "gemv_conv1x1_buf");
                    if (min_time > cost_time) {
                        local_size = ksize;
                        min_time = cost_time;
                    }
                }
            }
            buildOption.emplace("-DWGS=" + std::to_string(local_size));
            mGlobalWorkSize = {static_cast<uint32_t>(local_size), static_cast<uint32_t>(UP_DIV(outChannel, 8)),
                               static_cast<uint32_t>(UP_DIV(global_y, 4))};
            unit.kernel = mOpenCLBackend->getOpenCLRuntime()->buildKernel("gemv_conv1x1_buf", "gemv_conv_c8_buf",
                                                                          buildOption, mOpenCLBackend->getPrecision());
            if (nullptr == unit.kernel) {
                mTuneError = NOT_SUPPORT;
                return;
            }
            uint32_t maxWorkGroupSize =
                static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(unit.kernel));
            uint32_t idx = 0;
            cl_int ret = CL_SUCCESS;
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mGlobalWorkSize[0]));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mGlobalWorkSize[1]));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mGlobalWorkSize[2]));
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mConvGemmInpTensor.get()));
            if (mResource->mUseImage) {
                ret |= unit.kernel->get().setArg(idx++, *mResource->mKernelImage.get());
            } else {
                ret |= unit.kernel->get().setArg(idx++, *mResource->mKernelBuffer.get());
            }
            ret |= unit.kernel->get().setArg(idx++, *mResource->mDequantScaleOffsetBuffer.get());
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mResource->mBias.get()));
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mConvGemmOutTensor.get()));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(outputChannelAlign8));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(inputChannelAlign));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(outputChannelBlocks));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(inputChannelBlocks));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(inputChannels));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(blockNum));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(blockDim));
            ret |= unit.kernel->get().setArg(idx++, static_cast<float>(mResource->mCoef));
            MNN_CHECK_CL_SUCCESS(ret, "setArg gemv_conv_c8_buf");
            mLocalWorkSize = {static_cast<uint32_t>(local_size), 1, 1};
            mOpenCLBackend->recordKernel3d(unit.kernel, mGlobalWorkSize, mLocalWorkSize);
            unit.globalWorkSize = {mGlobalWorkSize[0], mGlobalWorkSize[1], mGlobalWorkSize[2]};
            unit.localWorkSize = {mLocalWorkSize[0], mLocalWorkSize[1], mLocalWorkSize[2]};
        }
        {
            auto& unit = mUnits[2];
            unit.kernel = mOpenCLBackend->getOpenCLRuntime()->buildKernel(
                "gemm_conv1x1_layout_buf", "gemm_nhwc_to_c4nhw4", layoutOptions, mOpenCLBackend->getPrecision());
            if (nullptr == unit.kernel) {
                mTuneError = NOT_SUPPORT;
                return;
            }
            uint32_t maxWorkGroupSize =
                static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(unit.kernel));
            mGlobalWorkSize = {static_cast<uint32_t>(UP_DIV(global_y, 4)),
                               static_cast<uint32_t>(UP_DIV(outChannel, 4))};
            uint32_t idx = 0;
            cl_int ret = CL_SUCCESS;
            ret |= unit.kernel->get().setArg(idx++, mGlobalWorkSize[0]);
            ret |= unit.kernel->get().setArg(idx++, mGlobalWorkSize[1]);
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mConvGemmOutTensor.get()));
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(output));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(global_y));
            ret |= unit.kernel->get().setArg(idx++, static_cast<int>(outputChannelAlign8));
            MNN_CHECK_CL_SUCCESS(ret, "setArg gemm_nhwc_to_c4nhw4");
            mLocalWorkSize = localWS2DDefault(mGlobalWorkSize, maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(),
                                              "gemm_nhwc_to_c4nhw4", unit.kernel, mOpenCLBackend->getCLTuneLevel(),
                                              "gemm_conv1x1_layout_buf")
                                 .first;
            mOpenCLBackend->recordKernel2d(unit.kernel, mGlobalWorkSize, mLocalWorkSize);
            unit.globalWorkSize = {mGlobalWorkSize[0], mGlobalWorkSize[1]};
            unit.localWorkSize = {mLocalWorkSize[0], mLocalWorkSize[1]};
        }
        return;
    }
    // Create image1d_buffer_t for input (global_y > 16 path)
    {
        auto runtime = mOpenCLBackend->getOpenCLRuntime();
        if (runtime->isClCreateImageAvailable()) {
            cl_int err = CL_SUCCESS;
            cl_image_format format;
            format.image_channel_order = CL_RGBA;
            format.image_channel_data_type = (mOpenCLBackend->fpBytes() == 2) ? CL_HALF_FLOAT : CL_FLOAT;

            cl_image_desc desc;
            memset(&desc, 0, sizeof(desc));
            desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            desc.image_width = input->elementSize() / 4;
            desc.buffer = openCLBuffer(input)();

            if (mGemmInputImage1d != nullptr) {
                clReleaseMemObject(mGemmInputImage1d);
                mGemmInputImage1d = nullptr;
            }
            mGemmInputImage1d = clCreateImage(runtime->context()(), CL_MEM_READ_ONLY, &format, &desc, nullptr, &err);
            if (err == CL_SUCCESS && mGemmInputImage1d != nullptr) {
                buildOption.emplace("-DUSE_IMAGE1D_INPUT");
            } else {
                if (mGemmInputImage1d != nullptr) {
                    clReleaseMemObject(mGemmInputImage1d);
                }
                mGemmInputImage1d = nullptr;
            }
        }
    }
    // Tune b4 vs b8 for int4 when tuning is enabled
    if (mResource->mNumQuantBit == 4 && global_y >= 8 && mOpenCLBackend->getCLTuneLevel() != None) {
        int minTime = INT_MAX;
        int bestBatchTile = batchTile;
        for (int bt : {4, 8}) {
            std::string kn = "gemm_b" + std::to_string(bt) + "_c8_int4_buf";
            int leaves = global_y % bt;
            std::set<std::string> opt = mResource->mBuildOptions;
            opt.emplace("-DINPUT_CHANNEL_LEAVES_NUM=" + std::to_string(inputChannelLeaves));
            opt.emplace("-DINPUT_BATCH_LEAVES_NUM=" + std::to_string(leaves));
            if (mResource->mUseImage)
                opt.emplace("-DUSE_IMAGE");
            if (mGemmInputImage1d != nullptr)
                opt.emplace("-DUSE_IMAGE1D_INPUT");
            const char* programName = lowMemoryGemmProgram(4, bt);
            auto tuneKernel =
                mOpenCLBackend->getOpenCLRuntime()->buildKernel(programName, kn, opt, mOpenCLBackend->getPrecision());
            if (nullptr == tuneKernel) {
                MNN_ERROR("OpenCL tuning candidate gemm_b_c8_int4 (bt=%d) build failed, skip\n", bt);
                continue;
            }
            uint32_t maxWGS =
                static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(tuneKernel));
            std::vector<uint32_t> gws = {static_cast<uint32_t>(UP_DIV(global_y, bt)),
                                         static_cast<uint32_t>(UP_DIV(outChannel, 8))};
            uint32_t tidx = 0;
            cl_int tret = CL_SUCCESS;
            tret |= tuneKernel->get().setArg(tidx++, gws[0]);
            tret |= tuneKernel->get().setArg(tidx++, gws[1]);
            if (mGemmInputImage1d != nullptr) {
                tret |= tuneKernel->get().setArg(tidx++, sizeof(cl_mem), &mGemmInputImage1d);
            } else {
                tret |= tuneKernel->get().setArg(tidx++, openCLBuffer(input));
            }
            if (mResource->mUseImage) {
                tret |= tuneKernel->get().setArg(tidx++, *mResource->mKernelImage.get());
            } else {
                tret |= tuneKernel->get().setArg(tidx++, *mResource->mKernelBuffer.get());
            }
            tret |= tuneKernel->get().setArg(tidx++, *mResource->mDequantScaleOffsetBuffer.get());
            tret |= tuneKernel->get().setArg(tidx++, openCLBuffer(mResource->mBias.get()));
            tret |= tuneKernel->get().setArg(tidx++, openCLBuffer(output));
            tret |= tuneKernel->get().setArg(tidx++, static_cast<int>(global_y));
            tret |= tuneKernel->get().setArg(tidx++, static_cast<int>(outputChannelAlign));
            tret |= tuneKernel->get().setArg(tidx++, static_cast<int>(inputChannelAlign));
            tret |= tuneKernel->get().setArg(tidx++, static_cast<int>(blockNum));
            tret |= tuneKernel->get().setArg(tidx++, static_cast<int>(blockDim));
            tret |= tuneKernel->get().setArg(tidx++, mResource->mCoef);
            MNN_CHECK_CL_SUCCESS(tret, "setArg low-memory GEMM tune");
            auto retTune =
                localWS2DDefault(gws, maxWGS, mOpenCLBackend->getOpenCLRuntime(), kn + info, tuneKernel,
                                 mOpenCLBackend->getCLTuneLevel(), programName,
                                 lowMemoryGemmLwsShortlist(mOpenCLBackend->getOpenCLRuntime()->getGpuType(), 4, bt));
            if (retTune.second < minTime) {
                minTime = retTune.second;
                bestBatchTile = bt;
            }
        }
        // Update selection based on tuning result
        batchTile = bestBatchTile;
        kernelName = "gemm_b" + std::to_string(batchTile) + "_c8_int4_buf";
        inputBatchLeaves = global_y % batchTile;
        buildOption = mResource->mBuildOptions;
        buildOption.emplace("-DINPUT_CHANNEL_LEAVES_NUM=" + std::to_string(inputChannelLeaves));
        buildOption.emplace("-DINPUT_BATCH_LEAVES_NUM=" + std::to_string(inputBatchLeaves));
        if (mResource->mUseImage)
            buildOption.emplace("-DUSE_IMAGE");
        if (mGemmInputImage1d != nullptr)
            buildOption.emplace("-DUSE_IMAGE1D_INPUT");
    }
    const char* programName = lowMemoryGemmProgram(mResource->mNumQuantBit, batchTile);
    unit.kernel = mOpenCLBackend->getOpenCLRuntime()->buildKernel(programName, kernelName, buildOption,
                                                                  mOpenCLBackend->getPrecision());
    if (nullptr == unit.kernel) {
        mTuneError = NOT_SUPPORT;
        return;
    }
    uint32_t maxWorkGroupSize =
        static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(unit.kernel));

    mGlobalWorkSize = {static_cast<uint32_t>(UP_DIV(global_y, batchTile)),
                       static_cast<uint32_t>(UP_DIV(outChannel, 8))};
    uint32_t idx = 0;
    cl_int ret = CL_SUCCESS;
    ret |= unit.kernel->get().setArg(idx++, mGlobalWorkSize[0]);
    ret |= unit.kernel->get().setArg(idx++, mGlobalWorkSize[1]);
    if (mGemmInputImage1d != nullptr) {
        ret |= unit.kernel->get().setArg(idx++, sizeof(cl_mem), &mGemmInputImage1d);
    } else {
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(input));
    }
    if (mResource->mUseImage) {
        ret |= unit.kernel->get().setArg(idx++, *mResource->mKernelImage.get());
    } else {
        ret |= unit.kernel->get().setArg(idx++, *mResource->mKernelBuffer.get());
    }
    ret |= unit.kernel->get().setArg(idx++, *mResource->mDequantScaleOffsetBuffer.get());
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mResource->mBias.get()));
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(output));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(global_y));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(outputChannelAlign));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(inputChannelAlign));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(blockNum));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(blockDim));
    ret |= unit.kernel->get().setArg(idx++, mResource->mCoef);
    MNN_CHECK_CL_SUCCESS(ret, "setArg low-memory GEMM");
    mLocalWorkSize = localWS2DDefault(mGlobalWorkSize, maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(),
                                      kernelName + info, unit.kernel, mOpenCLBackend->getCLTuneLevel(), programName,
                                      lowMemoryGemmLwsShortlist(mOpenCLBackend->getOpenCLRuntime()->getGpuType(),
                                                                mResource->mNumQuantBit, batchTile))
                         .first;
    mOpenCLBackend->recordKernel2d(unit.kernel, mGlobalWorkSize, mLocalWorkSize);
    unit.globalWorkSize = {mGlobalWorkSize[0], mGlobalWorkSize[1]};
    unit.localWorkSize = {mLocalWorkSize[0], mLocalWorkSize[1]};
    return;
}

void ConvBufLowMemoryExecution::prebuildOpenCLPrograms(const std::vector<Tensor*>& inputs,
                                                       const std::vector<Tensor*>& outputs) {
    submitPrebuildPrograms(inputs, outputs);
}

void ConvBufLowMemoryExecution::submitPrebuildPrograms(const std::vector<Tensor*>& inputs,
                                                       const std::vector<Tensor*>& outputs) {
    auto* runtime = mOpenCLBackend->getOpenCLRuntime();
    if (!runtime) {
        return;
    }
    const int precision = mOpenCLBackend->getPrecision();
    const auto inputShape = tensorShapeFormat(inputs[0]);
    const auto outputShape = tensorShapeFormat(outputs[0]);
    auto submit = [&](const char* program, const std::set<std::string>& options, bool highPriority = false,
                      bool exactFirst = false) {
        runtime->submitPrebuild(program, options, precision, nullptr, nullptr, highPriority, exactFirst);
    };

    if (!mResource->mConv1x1Opt) {
        const int itemC[] = {4, 4, 4, 8};
        const int itemH[] = {1, 1, 1, 1};
        const int itemW[] = {1, 2, 4, 4};
        for (int i = 0; i < 4; ++i) {
            auto options = mResource->mBuildOptions;
            configureConv3x3Window(options, *mResource, mOpenCLBackend, itemC[i], outputShape[2]);
            if (itemC[i] == 8 && outputShape[3] % itemC[i] > 0 && outputShape[3] % itemC[i] <= 4) {
                options.emplace("-DCHANNEL_BOUNDARY_PROTECT");
            }
            if (outputShape[2] % itemW[i] != 0 || outputShape[1] % itemH[i] != 0) {
                options.emplace("-DBLOCK_LEAVE");
            }
            if (inputShape[3] % 4 != 0) {
                options.emplace("-DINPUT_CHANNEL_BOUNDARY_PROTECT");
            }
            submit("conv_2d_int_buf", options);
        }
        return;
    }

    auto imageOptions = mResource->mBuildOptions;
    if (mResource->mUseImage) {
        imageOptions.emplace("-DUSE_IMAGE");
    }
    const int globalY = outputShape[0] * outputShape[1] * outputShape[2];
    const int blockDim = mResource->mInputChannel / mResource->mBlockSize;
    const bool canUseInputImage = runtime->isClCreateImageAvailable();
    const bool tuneAllWgs = mOpenCLBackend->getCLTuneLevel() != None && mOpenCLBackend->getCLTuneLevel() != Fast;

    auto submitNativeGemm = [&](const char* program, const std::set<std::string>& options) {
        if (canUseInputImage) {
            auto imageInputOptions = options;
            imageInputOptions.emplace("-DUSE_IMAGE1D_INPUT");
            submit(program, imageInputOptions, true, true);
        } else {
            submit(program, options, true, true);
        }
    };
    auto submitFpGemm = [&]() {
        submit("gemm_conv1x1_inverse_quant_buf", imageOptions, true, true);
        submit("gemm_buf", mResource->mBuildOptions, true, true);
        const int mVec = globalY % 8 == 0 ? 8 : (globalY % 4 == 0 ? 4 : 1);
        auto options = mResource->mBuildOptions;
        options.emplace("-DM_VEC=" + std::to_string(mVec));
        submit("gemm_buf", options, true, true);

        auto shape = getFPWeightGemmShape(inputShape, outputShape, mResource->mInputChannel, mResource->mOutputChannel);
        auto gemmSize = StrassenMatrixComputor::getLeafGemmSize(shape.alignM, shape.alignK, shape.alignN, 3,
                                                                mOpenCLBackend->fpBytes(), false);
        if (gemmSize[0] != shape.alignM || gemmSize[1] != shape.alignN || gemmSize[2] != shape.alignK) {
            submit("strassen_binary_buf", {"-DVEC_H=1"}, true);
            submit("strassen_binary_buf", {"-DOPERATOR=in0+in1", "-DVEC_H=1"}, true);
            submit("strassen_binary_buf", {"-DOPERATOR=in0-in1", "-DVEC_H=1"}, true);
        }
        for (const auto& gemmOptions :
             getGemmPrebuildOptions(gemmSize, precision, mOpenCLBackend->getCLTuneLevel(), runtime)) {
            submit("matmul_params_buf", gemmOptions, true);
        }
    };

    const bool useLocalMem = inputShape[3] >= 32;
    const bool narrowQuant =
        mResource->mNumQuantBit == 4 || mResource->mNumQuantBit == 3 || mResource->mNumQuantBit == 2;
    const int gemvInputLeaves = useLocalMem ? inputShape[3] % (narrowQuant ? 4 : 2) : blockDim % (narrowQuant ? 4 : 2);
    auto submitGemv = [&](bool computeBatch, bool useInputImage, int wgs) {
        auto options = imageOptions;
        if (computeBatch) {
            options.emplace("-DCOMPUTE_BATCH");
        } else {
            if (outputShape[3] % 8 != 0) {
                options.emplace("-DOUTPUT_CHANNEL_LEAVES");
            }
            options.emplace("-DINPUT_CHANNEL_LEAVES_NUM=" + std::to_string(gemvInputLeaves));
            if (useInputImage) {
                options.emplace("-DUSE_IMAGE1D_INPUT");
            }
        }
        options.emplace("-DWGS=" + std::to_string(wgs));
        submit("gemv_conv1x1_buf", options, true);
    };
    auto submitGemvCandidates = [&](bool computeBatch) {
        if (computeBatch) {
            if (tuneAllWgs) {
                const int candidates[] = {64, 128, 256};
                for (int wgs : candidates) {
                    submitGemv(true, false, wgs);
                }
            } else {
                submitGemv(true, false, 64);
            }
            return;
        }
        const bool useInputImage = mResource->mNumQuantBit == 4 && canUseInputImage;
        if (tuneAllWgs && useLocalMem) {
            const int candidates[] = {64, 128, 256};
            for (int wgs : candidates) {
                submitGemv(false, useInputImage, wgs);
            }
        } else {
            submitGemv(false, useInputImage, useLocalMem ? 128 : 1);
        }
    };

    if (globalY == 1) {
        submitGemvCandidates(false);
        return;
    }
    if (mResource->mNumQuantBit == 2 || mResource->mNumQuantBit == 3) {
        submitFpGemm();
        return;
    }
    if (globalY <= 16) {
        submit("gemm_conv1x1_layout_buf", {}, true);
        submitGemvCandidates(true);
        submitGemvCandidates(false);
        return;
    }

    const bool tuneGemmPaths = mOpenCLBackend->getCLTuneLevel() != None;
    const bool mayUseNativeGemm = tuneGemmPaths || globalY <= 512;
    const bool mayUseFpGemm = tuneGemmPaths || globalY > 512;
    if (mayUseNativeGemm) {
        auto submitNativeGemmTile = [&](int batchTile) {
            auto options = imageOptions;
            options.emplace("-DINPUT_CHANNEL_LEAVES_NUM=" + std::to_string(blockDim % 4));
            options.emplace("-DINPUT_BATCH_LEAVES_NUM=" + std::to_string(globalY % batchTile));
            submitNativeGemm(lowMemoryGemmProgram(mResource->mNumQuantBit, batchTile), options);
        };
        if (mResource->mNumQuantBit == 4 && tuneGemmPaths) {
            submitNativeGemmTile(4);
            submitNativeGemmTile(8);
        } else {
            submitNativeGemmTile(mResource->mNumQuantBit == 4 && globalY >= 32 ? 8 : 4);
        }
    }
    if (mayUseFpGemm) {
        submitFpGemm();
    }
    submitGemvCandidates(false);
}

ConvBufLowMemoryExecution::ConvBufLowMemoryExecution(const std::vector<Tensor*>& inputs,
                                                     const std::vector<Tensor*>& outputs, const MNN::Op* op,
                                                     Backend* backend)
    : ConvBufCommonExecution(op->main_as_Convolution2D(), backend), CommonExecution(backend, op) {
    if (!mConvComValid) {
        mValid = false;
        return;
    }
#ifdef LOG_VERBOSE
    MNN_PRINT("Start ConvBufLowMemoryExecution init !\n");
#endif
    mOpenCLBackend = static_cast<OpenCLBackend*>(backend);
    const auto* conv2dParams = op->main_as_Convolution2D();
    const auto* conv2dCommonParams = conv2dParams->common();
    mResource->mConv2dParams = conv2dParams;
    mResource->mConv2dCommonParams = conv2dCommonParams;
    mResource->mStrides = {conv2dCommonParams->strideY(), conv2dCommonParams->strideX()};
    mResource->mDilations = {conv2dCommonParams->dilateY(), conv2dCommonParams->dilateX()};
    auto padding = ConvolutionCommon::convolutionPad(inputs[0], outputs[0], conv2dCommonParams);
    mPaddings[0] = padding.second; // padY
    mPaddings[1] = padding.first;  // padX

    mResource->mKernelWidth = conv2dCommonParams->kernelX();
    mResource->mKernelHeight = conv2dCommonParams->kernelY();
    mResource->mInputChannel = conv2dCommonParams->inputCount();
    mResource->mOutputChannel = conv2dCommonParams->outputCount();

    // select opt conv method
    if (mResource->mKernelHeight == mResource->mKernelWidth && mResource->mKernelHeight == 1 &&
        mResource->mStrides[0] == 1 && mResource->mStrides[1] == 1 && conv2dCommonParams->dilateX() == 1 &&
        conv2dCommonParams->dilateY() == 1 && convHasNoPadding(conv2dCommonParams, inputs[0], outputs[0])) {
        set1x1WeightLowMemory();
        mResource->mConv1x1Opt = true;
    } else {
        // set mFilter for not 1x1 case
        setGeneralWeightLowMemory();
    }
    // Create Kernel
    if (conv2dCommonParams->relu()) {
        mResource->mBuildOptions.emplace("-DRELU");
    } else if (conv2dCommonParams->relu6()) {
        mResource->mBuildOptions.emplace("-DRELU6");
    }
    mResource->mBuildOptions.emplace("-DQUANT_BIT=" + std::to_string(mResource->mNumQuantBit));

#ifdef LOG_VERBOSE
    MNN_PRINT("end ConvBufLowMemoryExecution init !\n");
#endif
}

ConvBufLowMemoryExecution::ConvBufLowMemoryExecution(std::shared_ptr<ConvBufResource> resource, const MNN::Op* op,
                                                     Backend* backend)
    : ConvBufCommonExecution(backend), CommonExecution(backend, op) {
    mResource = resource;
    const auto* conv2dParams = op->main_as_Convolution2D();
    const auto* conv2dCommonParams = conv2dParams->common();
    mResource->mConv2dParams = conv2dParams;
    mResource->mConv2dCommonParams = conv2dCommonParams;
}

ConvBufLowMemoryExecution::~ConvBufLowMemoryExecution() {
    if (mInputImage1d != nullptr) {
        clReleaseMemObject(mInputImage1d);
        mInputImage1d = nullptr;
    }
    if (mGemmInputImage1d != nullptr) {
        clReleaseMemObject(mGemmInputImage1d);
        mGemmInputImage1d = nullptr;
    }
}

bool ConvBufLowMemoryExecution::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (!mValid) {
        return false;
    }
    if (nullptr == dst) {
        return true;
    }
    if (op->type() == OpType_GatherV2) {
        if (!SharedGatherBufExecution::validResource(mResource)) {
            return false;
        }
        *dst = new SharedGatherBufExecution(mResource, op, bn);
        return true;
    }
    *dst = new ConvBufLowMemoryExecution(mResource, op, bn);
    return true;
}

ErrorCode ConvBufLowMemoryExecution::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
#ifdef LOG_VERBOSE
    MNN_PRINT("Start ConvBufLowMemoryExecution onResize !\n");
#endif
    // Resize-time failures go to mTuneError, not mValid: Pipeline checks valid() before
    // calling onResize, so poisoning mValid here would make the cached execution unusable.
    mTuneError = NO_ERROR;
    auto runTime = mOpenCLBackend->getOpenCLRuntime();
    mOpenCLBackend->startRecord(mRecording);
    mUnits.resize(1);
    auto input = inputs[0];
    auto output = outputs[0];
    auto padding = ConvolutionCommon::convolutionPad(input, output, mResource->mConv2dCommonParams);
    mPaddings[0] = padding.second; // padY
    mPaddings[1] = padding.first;  // padX
    // onclone default use conv1x1Opt, need reset
    std::vector<int> outputShape = tensorShapeFormat(output);
    const int batch = outputShape.at(0) * outputShape.at(1) * outputShape.at(2);
    mUseFPWeight = false;
    if (mResource->mConv1x1Opt) {
        if (batch == 1) {
            tuneGemvLowMemory(input, output);
        } else {
            // 2/3 bit have no dedicated GEMM kernel yet; always fall back to inverse-quant + FP gemm.
            if (mResource->mNumQuantBit == 2 || mResource->mNumQuantBit == 3) {
                mUseFPWeight = true;
                useFPWeightGemmLowMemory(input, output);
            } else {
                std::pair<std::vector<uint32_t>, uint32_t> tuneInfo;
                std::string info = "convBufLowMemory_" + std::to_string(mResource->mInputChannel) + "_" +
                                   std::to_string(mResource->mOutputChannel);
                if (batch > 16) {
                    if (getTunedInfo(info, {static_cast<unsigned int>(batch)}, tuneInfo,
                                     mOpenCLBackend->getOpenCLRuntime(), mOpenCLBackend->getCLTuneLevel())) {
                        mUseFPWeight = tuneInfo.first[0];
                    } else {
                        // The Fast level expects to compare the performance of two branches during the resize stage.
                        // Since this uses heuristic settings, tuning is skipped.
                        if (mOpenCLBackend->getCLTuneLevel() != None) {
                            setRecordClose closeRecord(mOpenCLBackend);
                            tuneGemmLowMemory(input, output);
                            if (NO_ERROR == mTuneError) {
                                auto shortBatchTime = getExecuteTime();
                                mUseFPWeight = true;
                                useFPWeightGemmLowMemory(input, output);
                                if (NO_ERROR != mTuneError) {
                                    mTuneError = NO_ERROR;
                                    mUseFPWeight = false;
                                } else {
                                    auto longBatchTime = getExecuteTime();
                                    mUseFPWeight = false;
                                    if (longBatchTime < shortBatchTime) {
                                        mUseFPWeight = true;
                                    }
                                }
                                std::pair<std::vector<uint32_t>, uint32_t> tuneInfoTmp =
                                    std::make_pair<std::vector<uint32_t>, uint32_t>({mUseFPWeight}, 0);
                                const char* tunePrograms =
                                    mResource->mNumQuantBit == 4
                                        ? "gemm_conv1x1_int4_b4_buf;gemm_conv1x1_int4_b8_buf;"
                                          "gemm_conv1x1_inverse_quant_buf;gemm_buf;"
                                          "matmul_params_buf;strassen_binary_buf"
                                        : "gemm_conv1x1_int8_b4_buf;gemm_conv1x1_inverse_quant_buf;"
                                          "gemm_buf;matmul_params_buf;strassen_binary_buf";
                                setTunedInfo(info, {static_cast<unsigned int>(batch)}, tuneInfoTmp,
                                             mOpenCLBackend->getOpenCLRuntime(), tunePrograms);
                            }
                        } else {
                            if (batch > 512) {
                                mUseFPWeight = true;
                            }
                        }
                    }
                }
                if (NO_ERROR == mTuneError) {
                    if (mUseFPWeight) {
                        useFPWeightGemmLowMemory(input, output);
                        if (NO_ERROR != mTuneError) {
                            // FP weights need extra temp buffers; the quantized gemm path does not.
                            mTuneError = NO_ERROR;
                            mUseFPWeight = false;
                            tuneGemmLowMemory(input, output);
                        }
                    } else {
                        tuneGemmLowMemory(input, output);
                    }
                }
            }
        }
    } else {
        tuneGeneralCaseLowMemory(input, output);
    }
    if (NO_ERROR != mTuneError) {
        mOpenCLBackend->endRecord(mRecording);
        return mTuneError;
    }
    for (auto& unit : mUnits) {
        bool lws_null = true;
        for (size_t i = 0; i < unit.globalWorkSize.dimensions(); ++i) {
            unit.globalWorkSize.get()[i] =
                ROUND_UP(unit.globalWorkSize.get()[i], std::max((size_t)1, unit.localWorkSize.get()[i]));
            if (unit.localWorkSize.get()[i] != 0) {
                lws_null = false;
            }
        }
        if (lws_null) {
            unit.localWorkSize = cl::NullRange;
        }
    }
    mOpenCLBackend->endRecord(mRecording);
#ifdef LOG_VERBOSE
    MNN_PRINT("end ConvBufLowMemoryExecution onResize !\n");
#endif
    return NO_ERROR;
}

static inline int addExecuteTimeSat(int acc, unsigned int t) {
    if (0 == t) {
        return acc;
    }
    if (t > (unsigned int)INT_MAX || acc > INT_MAX - (int)t) {
        return INT_MAX;
    }
    return acc + (int)t;
}

int ConvBufLowMemoryExecution::getExecuteTime() {
    for (auto& unit : mUnits) {
        bool lws_null = true;
        for (size_t i = 0; i < unit.globalWorkSize.dimensions(); ++i) {
            unit.globalWorkSize.get()[i] =
                ROUND_UP(unit.globalWorkSize.get()[i], std::max((size_t)1, unit.localWorkSize.get()[i]));
            if (unit.localWorkSize.get()[i] != 0) {
                lws_null = false;
            }
        }
        if (lws_null) {
            unit.localWorkSize = cl::NullRange;
        }
    }
    int executeTime = 0;
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    auto res = CL_SUCCESS;
    if (mUseFPWeight) {
        // arrange input and weight
        int i = 0;
        for (; i < 2; ++i) {
            auto unit = mUnits[i];
            cl::Event event;
            res = runtime->commandQueue().enqueueNDRangeKernel(unit.kernel->get(), cl::NullRange, unit.globalWorkSize,
                                                               unit.localWorkSize, nullptr, &event);
            executeTime = addExecuteTimeSat(executeTime, runtime->getEventTime(event));
        }
        // call gemm execute
        int strassenTime = mStrassenComputor->getExecuteTime();
        if (strassenTime < 0) {
            strassenTime = INT_MAX;
        }
        executeTime = addExecuteTimeSat(executeTime, (unsigned int)strassenTime);

        // rearrange output
        for (; i < mUnits.size(); ++i) {
            auto unit = mUnits[i];
            cl::Event event;
            res = runtime->commandQueue().enqueueNDRangeKernel(unit.kernel->get(), cl::NullRange, unit.globalWorkSize,
                                                               unit.localWorkSize, nullptr, &event);
            executeTime = addExecuteTimeSat(executeTime, runtime->getEventTime(event));
        }
    } else {
        for (auto& unit : mUnits) {
            cl::Event event;
            res = runtime->commandQueue().enqueueNDRangeKernel(unit.kernel->get(), cl::NullRange, unit.globalWorkSize,
                                                               unit.localWorkSize, nullptr, &event);
            executeTime = addExecuteTimeSat(executeTime, runtime->getEventTime(event));
        }
    }
    return executeTime;
}

ErrorCode ConvBufLowMemoryExecution::onExecute(const std::vector<Tensor*>& inputs,
                                               const std::vector<Tensor*>& outputs) {
#ifdef LOG_VERBOSE
    MNN_PRINT("Start ConvBufLowMemoryExecution onExecute !\n");
#endif
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
#ifdef ENABLE_OPENCL_TIME_PROFILER
    int idx = 0;
#else
    if (mOpenCLBackend->isUseRecordQueue()) {
        mOpenCLBackend->addRecord(mRecording, mOpRecordUpdateInfo);
        return NO_ERROR;
    }
#endif
    auto res = CL_SUCCESS;
    if (mUseFPWeight) {
        // arrange input and weight
        int i = 0;
        for (; i < 2; ++i) {
            auto unit = mUnits[i];
#ifdef ENABLE_OPENCL_TIME_PROFILER
            cl::Event event;
            res = runtime->commandQueue().enqueueNDRangeKernel(unit.kernel->get(), cl::NullRange, unit.globalWorkSize,
                                                               unit.localWorkSize, nullptr, &event);
            runtime->pushEvent({EnumNameOpType(mOpType) + std::to_string(idx++), event});
#else
            res = runtime->commandQueue().enqueueNDRangeKernel(unit.kernel->get(), cl::NullRange, unit.globalWorkSize,
                                                               unit.localWorkSize);
#endif
            MNN_CHECK_CL_SUCCESS(res, EnumNameOpType(mOpType));
        }
        // call gemm execute
        mStrassenComputor->onExecute();

        // rearrange output
        for (; i < mUnits.size(); ++i) {
            auto unit = mUnits[i];
#ifdef ENABLE_OPENCL_TIME_PROFILER
            cl::Event event;
            res = runtime->commandQueue().enqueueNDRangeKernel(unit.kernel->get(), cl::NullRange, unit.globalWorkSize,
                                                               unit.localWorkSize, nullptr, &event);
            runtime->pushEvent({EnumNameOpType(mOpType) + std::to_string(idx++), event});
#else
            res = runtime->commandQueue().enqueueNDRangeKernel(unit.kernel->get(), cl::NullRange, unit.globalWorkSize,
                                                               unit.localWorkSize);
#endif
            MNN_CHECK_CL_SUCCESS(res, EnumNameOpType(mOpType));
        }
    } else {
        for (auto& unit : mUnits) {
#ifdef ENABLE_OPENCL_TIME_PROFILER
            cl::Event event;
            res = runtime->commandQueue().enqueueNDRangeKernel(unit.kernel->get(), cl::NullRange, unit.globalWorkSize,
                                                               unit.localWorkSize, nullptr, &event);
            runtime->pushEvent({EnumNameOpType(mOpType) + std::to_string(idx++), event});
#else
            res = runtime->commandQueue().enqueueNDRangeKernel(unit.kernel->get(), cl::NullRange, unit.globalWorkSize,
                                                               unit.localWorkSize);
#endif
            MNN_CHECK_CL_SUCCESS(res, EnumNameOpType(mOpType));
        }
    }
#ifdef LOG_VERBOSE
    MNN_PRINT("end ConvBufLowMemoryExecution onExecute !\n");
#endif
    return NO_ERROR;
}

} // namespace OpenCL
} // namespace MNN
#endif /* MNN_OPENCL_BUFFER_CLOSED */
#endif /* MNN_LOW_MEMORY */
