//
//  IndexedLinearBufExecution.cpp.inc
//  MNN
//
//  Created by MNN on 2026/09/29.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#if defined(MNN_SUPPORT_TRANSFORMER_FUSE) && !defined(MNN_OPENCL_BUFFER_CLOSED)
#include "IndexedLinearBufExecution.hpp"
#include "core/IndexedLinearCommon.hpp"
#include "half.hpp"
#include <climits>
#ifdef MNN_EXPERT_STREAMING
#include "CLExpertStreaming.hpp"
#endif

namespace MNN {
namespace OpenCL {

IndexedLinearBufExecution::IndexedLinearBufExecution(const Op* op, Backend* backend)
    : CommonExecution(backend, op),
      mInputMode(op->main_as_IndexedLinearParam()->inputMode()),
      mFuseSwiGLU(op->main_as_IndexedLinearParam()->fusedActivation() == UnaryOpOperation_SILU),
      mRouteWeight(op->main_as_IndexedLinearParam()->routeWeight()),
      mRouteEps(op->main_as_IndexedLinearParam()->routeEps()),
      mRouteScale(op->main_as_IndexedLinearParam()->routeScale()) {
    mValid = initResource(op);
}

IndexedLinearBufExecution::IndexedLinearBufExecution(const Op* op, Backend* backend, std::shared_ptr<Resource> resource)
    : CommonExecution(backend, op),
      mResource(std::move(resource)),
      mInputMode(op->main_as_IndexedLinearParam()->inputMode()),
      mFuseSwiGLU(op->main_as_IndexedLinearParam()->fusedActivation() == UnaryOpOperation_SILU),
      mRouteWeight(op->main_as_IndexedLinearParam()->routeWeight()),
      mRouteEps(op->main_as_IndexedLinearParam()->routeEps()),
      mRouteScale(op->main_as_IndexedLinearParam()->routeScale()) {}

bool IndexedLinearBufExecution::initResource(const Op* op) {
    mResource.reset(new Resource);
    auto& r = *mResource;
    if (!IndexedLinearCommon::dimensions(op, r.experts, r.inputChannels, r.outputChannels)) {
        return false;
    }
    auto backend = static_cast<OpenCLBackend*>(this->backend());
    auto runtime = backend->getOpenCLRuntime();
#ifdef MNN_EXPERT_STREAMING
    if (auto policy = WeightStreamingPolicy::fromBackend(backend)) {
        if (!policy->resource || policy->resource->backendType != MNN_FORWARD_OPENCL || !op->name()) {
            return false;
        }
        r.pool = static_cast<CLStreamingResource*>(policy->resource.get())->pool;
        if (!r.pool) {
            return false;
        }
        auto it = r.pool->indices.find(op->name()->str());
        if (it == r.pool->indices.end()) {
            return false;
        }
        r.bank = it->second;
        const auto& bank = r.pool->banks[r.bank];
        r.weightBits = bank.bits;
        r.groups = bank.groups;
        r.groupSize = r.inputChannels / bank.groups;
        r.weightStride = int(bank.sizes[0]);
        r.weights = r.pool->device[0];
        r.alpha = r.pool->device[1];
        r.bias = r.pool->device[2];
        return true;
    }
#endif
    const int64_t elements = (int64_t)r.inputChannels * r.outputChannels;
    if (elements > INT_MAX / 4) {
        return false;
    }
    auto allocate = [&](std::shared_ptr<cl::Buffer>& buffer, size_t bytes) {
        cl_int error = CL_SUCCESS;
        buffer.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_ONLY, std::max<size_t>(bytes, 4), nullptr, &error));
        return error == CL_SUCCESS;
    };
    for (int e = 0; e < r.experts; ++e) {
        auto data = IndexedLinearCommon::loadLinear(op, e, this->backend());
        std::vector<float> bias;
        if (!data || !IndexedLinearCommon::loadBias(op, e, bias)) {
            return false;
        }
        const bool floating = data->weightFloat.get() != nullptr;
        const int bits = floating ? (data->quan && data->quan->type() == 3 ? 16 : 32) :
                         (data->canUseInt4 ? 4 : 8);
        const int alphaComponents = !floating && data->asymmetric ? 2 : 1;
        const float* sourceAlpha = floating ? nullptr : data->getAlphaFloat();
        const int groups = floating ? 1 : data->alphaSize / (r.outputChannels * alphaComponents);
        if ((!floating && (!sourceAlpha || data->canUseInt2 || data->canUseInt3)) || groups <= 0 ||
            r.inputChannels % groups || (!floating && data->alphaSize != r.outputChannels * groups * alphaComponents)) {
            return false;
        }
        const int bytes = (elements * bits + 7) / 8;
        if (e == 0) {
            r.weightBits = bits;
            r.groups = groups;
            r.groupSize = r.inputChannels / groups;
            r.weightStride = ROUND_UP(bytes, 4);
            if (!allocate(r.weights, (size_t)r.experts * r.weightStride) ||
                !allocate(r.alpha, (size_t)r.experts * r.outputChannels * r.groups * 2 * sizeof(float)) ||
                !allocate(r.bias, (size_t)r.experts * r.outputChannels * sizeof(float))) {
                return false;
            }
        } else if (bits != r.weightBits || groups != r.groups) {
            return false;
        }
        std::vector<float> alpha(r.outputChannels * groups * 2, 0.0f);
        for (int index = 0; index < r.outputChannels * groups; ++index) {
            alpha[index * 2] = floating || !data->asymmetric ? 0.0f : sourceAlpha[index * 2];
            alpha[index * 2 + 1] = floating ? 1.0f : sourceAlpha[index * alphaComponents + alphaComponents - 1];
        }
        std::vector<half_float::half> halfWeight;
        const void* weight = floating ? (const void*)data->weightFloat.get() : (const void*)data->weight.get();
        if (bits == 16) {
            halfWeight.resize(elements);
            for (int i = 0; i < elements; ++i) halfWeight[i] = half_float::half(data->weightFloat.get()[i]);
            weight = halfWeight.data();
        }
        if ((!floating && data->weight.size() < bytes) || !weight) return false;
        auto& queue = runtime->commandQueue();
        cl_int error = queue.enqueueWriteBuffer(*r.weights, CL_TRUE, (size_t)e * r.weightStride, bytes, weight);
        error |= queue.enqueueWriteBuffer(*r.alpha, CL_TRUE, (size_t)e * alpha.size() * sizeof(float),
                                          alpha.size() * sizeof(float), alpha.data());
        error |= queue.enqueueWriteBuffer(*r.bias, CL_TRUE, (size_t)e * bias.size() * sizeof(float),
                                          bias.size() * sizeof(float), bias.data());
        if (error != CL_SUCCESS) return false;
    }
    return true;
}

bool IndexedLinearBufExecution::onClone(Backend* backend, const Op* op, Execution** dst) {
    if (!dst) return mValid;
    int experts, channels, outputs;
    if (!IndexedLinearCommon::dimensions(op, experts, channels, outputs) || experts != mResource->experts ||
        channels != mResource->inputChannels || outputs != mResource->outputChannels ||
        op->main_as_IndexedLinearParam()->inputMode() != mInputMode ||
        (op->main_as_IndexedLinearParam()->fusedActivation() == UnaryOpOperation_SILU) != mFuseSwiGLU ||
        op->main_as_IndexedLinearParam()->routeWeight() != mRouteWeight ||
        op->main_as_IndexedLinearParam()->routeEps() != mRouteEps ||
        op->main_as_IndexedLinearParam()->routeScale() != mRouteScale)
        return false;
    if (!backend || backend->type() != MNN_FORWARD_OPENCL ||
        static_cast<OpenCLBackend*>(backend)->getOpenCLRuntime() !=
        static_cast<OpenCLBackend*>(this->backend())->getOpenCLRuntime()) {
        return false;
    }
    *dst = new IndexedLinearBufExecution(op, backend, mResource);
    return true;
}

ErrorCode IndexedLinearBufExecution::onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if ((int)inputs.size() != (mRouteWeight ? 3 : 2) || outputs.size() != 1 || inputs[1]->dimensions() != 2 ||
        inputs[0]->getType() != halide_type_of<float>() || outputs[0]->getType() != halide_type_of<float>() ||
        inputs[1]->getType() != halide_type_of<int32_t>()) return NOT_SUPPORT;
    const auto& r = *mResource;
    const int tokens = inputs[1]->length(0), topk = inputs[1]->length(1);
    if (tokens <= 0 || topk <= 0 || (int64_t)tokens * topk > INT_MAX) return NOT_SUPPORT;
    auto x    = inputs[0];
    auto xDes = TensorUtils::getDescribe(x);
    int xChannels = 0;
    if (xDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
        if (mInputMode != 0 || x->dimensions() != 4 || x->length(2) != 1 || x->length(3) != 1 ||
            x->length(1) % 4 != 0) return NOT_SUPPORT;
        xChannels = x->length(1);
    } else {
        if (xDes->dimensionFormat != MNN_DATA_FORMAT_NCHW || x->dimensions() != (mInputMode == 0 ? 2 : 3))
            return NOT_SUPPORT;
        xChannels = x->length(x->dimensions() - 1);
    }
    for (auto tensor : (mRouteWeight ? std::vector<const Tensor*>{inputs[1], inputs[2]}
                                     : std::vector<const Tensor*>{inputs[1], outputs[0]})) {
        if (TensorUtils::getDescribe(tensor)->dimensionFormat != MNN_DATA_FORMAT_NCHW) return NOT_SUPPORT;
        int64_t stride = 1;
        for (int dimension = tensor->dimensions() - 1; dimension >= 0; --dimension) {
            if (tensor->length(dimension) < 0 || tensor->stride(dimension) != stride) return INPUT_DATA_ERROR;
            stride *= tensor->length(dimension);
            if (stride > INT_MAX) return INPUT_DATA_ERROR;
        }
    }
    const int rows = tokens * topk;
    if (mRouteWeight) {
        auto yDes = TensorUtils::getDescribe(outputs[0]);
        const bool wOk =
            (mRouteWeight == 2 || mRouteWeight == 3)
                ? (inputs[2]->elementSize() == (int64_t)tokens * r.experts &&
                   inputs[2]->length(inputs[2]->dimensions() - 1) == r.experts)
                : (inputs[2]->length(0) == tokens && inputs[2]->length(1) == topk);
        if (mInputMode != 1 || mFuseSwiGLU || yDes->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 ||
            outputs[0]->dimensions() != 4 || outputs[0]->length(0) != tokens ||
            outputs[0]->length(1) != r.outputChannels || outputs[0]->length(1) % 4 != 0 ||
            outputs[0]->length(2) != 1 || outputs[0]->length(3) != 1 || !wOk)
            return INPUT_DATA_ERROR;
    } else if (inputs[0]->length(0) != tokens || (mInputMode == 1 && inputs[0]->length(1) != topk) ||
        xChannels != r.inputChannels || outputs[0]->dimensions() != 3 ||
        outputs[0]->length(0) != tokens || outputs[0]->length(1) != topk ||
        outputs[0]->length(2) != r.outputChannels / (mFuseSwiGLU ? 2 : 1))
        return INPUT_DATA_ERROR;
    if (mRouteWeight && (inputs[0]->length(0) != tokens || inputs[0]->length(1) != topk ||
                         xChannels != r.inputChannels))
        return INPUT_DATA_ERROR;
    auto backend = static_cast<OpenCLBackend*>(this->backend());
    auto runtime = backend->getOpenCLRuntime();
    const auto maxItems = runtime->getMaxWorkItemSizes();
    if (maxItems.size() < 2 || maxItems[0] < 64 || maxItems[1] < 8) return NOT_SUPPORT;
    int tileM = tokens > 4 && (int64_t)rows >= (int64_t)r.experts * 8 && runtime->MaxWorkGroupSize() >= 128 &&
                        runtime->getMaxLocalMem() >= 6208
                    ? 32
                    : 8;
    int tileN = tileM == 32 ? 64 : 32;
    int localX = tileM == 32 ? 16 : 8;
    bool vectorGemm = runtime->getGpuType() == MALI && tileM == 32 && (r.weightBits == 4 || r.weightBits == 8) &&
                      r.inputChannels % 32 == 0 && r.outputChannels % 4 == 0 && r.groupSize % 4 == 0 &&
                      runtime->getMaxLocalMem() >= 12288;
    auto buildOptions = [&]() {
        auto options = std::set<std::string>{
            "-DWEIGHT_BITS=" + std::to_string(r.weightBits), "-DBANK_I=" + std::to_string(r.inputChannels),
            "-DBANK_O=" + std::to_string(r.outputChannels), "-DBANK_GROUPS=" + std::to_string(r.groups),
            "-DBANK_GROUP_SIZE=" + std::to_string(r.groupSize), "-DBANK_STRIDE=" + std::to_string(r.weightStride),
            "-DBANK_TOPK=" + std::to_string(topk),
            "-DBANK_TOKENS=" + std::to_string(tokens),
            "-DBANK_XC4=" + std::to_string(xDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ? 1 : 0),
            "-DBANK_INPUT_MODE=" + std::to_string(mInputMode), "-DFUSE_SILU_MUL=" + std::to_string(mFuseSwiGLU ? 1 : 0),
            "-DRW_RAW=" + std::to_string(mRouteWeight == 2 || mRouteWeight == 3 ? 1 : 0), "-DTILE_M=" + std::to_string(tileM),
            "-DTILE_N=" + std::to_string(tileN), "-DTILE_K=" + std::to_string(vectorGemm ? 32 : 16)};
#ifdef MNN_EXPERT_STREAMING
        if (r.pool && r.pool->recordStride) {
            options.insert("-DSTREAM_STRIDE=" + std::to_string(r.pool->recordStride));
        }
#endif
        if (mRouteWeight == 3) {
            options.insert("-DRW_LOGIT");
        }
        if (vectorGemm)
            options.insert("-DINDEXED_VECTOR_GEMM");
        return options;
    };
    auto options = buildOptions();
    mUnits.clear();
    auto kernel = [&](const char* name) -> std::shared_ptr<KernelWrap> {
        return runtime->buildKernel("indexed_linear_buf", name, options, backend->getPrecision());
    };
    auto record = [&](std::shared_ptr<KernelWrap> function, std::vector<uint32_t> global, std::vector<uint32_t> local) {
        backend->recordKernel3d(function, global, local);
        Unit unit;
        unit.kernel = function;
        unit.globalWorkSize = cl::NDRange(global[0], global[1], global[2]);
        unit.localWorkSize = cl::NDRange(local[0], local[1], local[2]);
        mUnits.emplace_back(std::move(unit));
    };
    auto encodeReduce = [&]() -> ErrorCode {
        if (!mRouteWeight) {
            return NO_ERROR;
        }
        auto reduce = kernel("indexed_linear_rw_reduce");
        if (!reduce) {
            return NOT_SUPPORT;
        }
        cl_int rerr = reduce->get().setArg(0, *mRouteTmp);
        rerr |= reduce->get().setArg(1, openCLBuffer(inputs[2]));
        rerr |= reduce->get().setArg(2, openCLBuffer(outputs[0]));
        rerr |= reduce->get().setArg(3, openCLBuffer(inputs[1]));
        rerr |= reduce->get().setArg(4, r.experts);
        rerr |= reduce->get().setArg(5, mRouteEps);
        rerr |= reduce->get().setArg(6, mRouteScale);
        if (rerr != CL_SUCCESS) {
            return NOT_SUPPORT;
        }
        uint32_t reduceLocal = 64;
        const uint32_t reduceMax = (uint32_t)runtime->getMaxWorkGroupSize(reduce);
        while (reduceLocal > 1 && (reduceLocal > reduceMax || reduceLocal > maxItems[0])) {
            reduceLocal /= 2;
        }
        if (reduceLocal > reduceMax || reduceLocal > maxItems[0]) {
            return NOT_SUPPORT;
        }
        record(reduce, {(uint32_t)r.outputChannels, (uint32_t)tokens, 1}, {reduceLocal, 1, 1});
        return NO_ERROR;
    };
#ifdef MNN_EXPERT_STREAMING
    if (r.pool) {
        if (backend->isUseRecordQueue()) {
            return NOT_SUPPORT;
        }
        const int slots = int(r.pool->slots.size());
        const bool single = tokens <= 4 && rows <= slots;
        // Keep the vector GEMM selected above: a small average can hide a few very hot experts.
        if (single && r.pool->recordStride && r.inputChannels % 4 == 0 && r.groupSize % 4 == 0 &&
            r.outputChannels % (mFuseSwiGLU ? 8 : 4) == 0) {
            options.insert("-DSTREAM_VECTOR_GEMV");
        } else if (!single && !vectorGemm && rows < int64_t(r.experts) * 16) {
            tileM = localX = 8;
            tileN = 32;
            options = buildOptions();
        }
        mStreamTile = single ? 0 : tileM;
        cl_int err = CL_SUCCESS;
        auto allocate = [&](std::shared_ptr<cl::Buffer>& dst, size_t bytes) {
            if (err == CL_SUCCESS) {
                dst.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_WRITE, bytes, nullptr, &err));
            }
        };
        allocate(mSlotIds, rows * sizeof(int));
        if (!single) {
            allocate(mOffsets, (slots + 1) * sizeof(int));
            allocate(mSortedRows, rows * sizeof(int));
            allocate(mTiles, size_t(rows) * 2 * sizeof(int));
        }
        if (mRouteWeight) {
            const int bytes = backend->getPrecision() == BackendConfig::Precision_Low ? 2 : 4;
            allocate(mRouteTmp, size_t(rows) * r.outputChannels * bytes);
        }
        if (err != CL_SUCCESS) {
            return OUT_OF_MEMORY;
        }
        auto proj = kernel(single ? "indexed_linear_gemv" : (vectorGemm ? "indexed_linear_gemm_vec" : "indexed_linear_gemm"));
        if (single && (!proj || runtime->getMaxWorkGroupSize(proj) < 64) && options.erase("-DSTREAM_VECTOR_GEMV")) {
            proj = kernel("indexed_linear_gemv");
        }
        if (!single && tileM == 32 && (!proj || runtime->getMaxWorkGroupSize(proj) < 128)) {
            mStreamTile = tileM = localX = 8;
            tileN = 32;
            vectorGemm = false;
            options = buildOptions();
            proj = kernel("indexed_linear_gemm");
        }
        if (!proj || runtime->getMaxWorkGroupSize(proj) < (single ? 64 : localX * 8) ||
            runtime->getMaxLocalMem() < (single ? (mFuseSwiGLU ? 2048 : 1024) : 2624)) {
            return NOT_SUPPORT;
        }
        auto& fn = proj->get();
        err = fn.setArg(0, openCLBuffer(inputs[0]));
        err |= fn.setArg(1, *mSlotIds);
#ifdef MNN_OPENCL_SVM_ENABLE
        if (r.pool->svm) {
            for (int j = 2; j <= 4; ++j) {
                err |= clSetKernelArgSVMPointer(fn.get(), j, r.pool->svm.get());
            }
        } else
#endif
        {
            err |= fn.setArg(2, *r.weights);
            err |= fn.setArg(3, *r.alpha);
            err |= fn.setArg(4, *r.bias);
        }
        err |= fn.setArg(5, mRouteWeight ? *mRouteTmp : openCLBuffer(outputs[0]));
        int arg = 6;
        if (single) {
            for (int value : {r.inputChannels, r.outputChannels, slots, topk, mInputMode, r.groups, r.groupSize, r.weightStride}) {
                err |= fn.setArg(arg++, value);
            }
            record(proj, {uint32_t(UP_DIV(r.outputChannels / (mFuseSwiGLU ? 2 : 1), 4)) * 64, uint32_t(rows), 1}, {64, 1, 1});
        } else {
            err |= fn.setArg(arg++, *mOffsets);
            err |= fn.setArg(arg++, *mSortedRows);
            err |= fn.setArg(arg++, *mTiles);
            for (int value : {r.inputChannels, r.outputChannels, topk, mInputMode, r.groups, r.groupSize, r.weightStride}) {
                err |= fn.setArg(arg++, value);
            }
            record(proj, {uint32_t(UP_DIV(r.outputChannels, tileN) * localX), 8, 1}, {uint32_t(localX), 8, 1});
        }
        if (err != CL_SUCCESS) {
            return NOT_SUPPORT;
        }
        return encodeReduce();
    }
#endif
    // Small-M execution avoids sorting and shares each activation across four
    // output channels while one dispatch covers all selected experts.
    if (tokens <= 4) {
        if (mRouteWeight) {
            auto function = kernel("indexed_linear_gemv_rw");
            if (!function || runtime->getMaxWorkGroupSize(function) < 64 || runtime->getMaxLocalMem() < 1024)
                return NOT_SUPPORT;
            uint32_t arg = 0;
            cl_int error = function->get().setArg(arg++, openCLBuffer(inputs[0]));
            error |= function->get().setArg(arg++, openCLBuffer(inputs[1]));
            error |= function->get().setArg(arg++, *r.weights);
            error |= function->get().setArg(arg++, *r.alpha);
            error |= function->get().setArg(arg++, *r.bias);
            error |= function->get().setArg(arg++, openCLBuffer(inputs[2]));
            error |= function->get().setArg(arg++, openCLBuffer(outputs[0]));
            error |= function->get().setArg(arg++, r.experts);
            error |= function->get().setArg(arg++, mRouteEps);
            error |= function->get().setArg(arg++, mRouteScale);
            if (error != CL_SUCCESS) return NOT_SUPPORT;
            record(function, {(uint32_t)UP_DIV(r.outputChannels, 4) * 64, (uint32_t)tokens, 1}, {64, 1, 1});
            return NO_ERROR;
        }
        auto function = kernel("indexed_linear_gemv");
        if (!function || runtime->getMaxWorkGroupSize(function) < 64 ||
            runtime->getMaxLocalMem() < (mFuseSwiGLU ? 2048 : 1024))
            return NOT_SUPPORT;
        uint32_t arg = 0;
        cl_int error = function->get().setArg(arg++, openCLBuffer(inputs[0]));
        error |= function->get().setArg(arg++, openCLBuffer(inputs[1]));
        error |= function->get().setArg(arg++, *r.weights);
        error |= function->get().setArg(arg++, *r.alpha);
        error |= function->get().setArg(arg++, *r.bias);
        error |= function->get().setArg(arg++, openCLBuffer(outputs[0]));
        for (int value : {r.inputChannels, r.outputChannels, r.experts, topk, mInputMode, r.groups, r.groupSize, r.weightStride}) {
            error |= function->get().setArg(arg++, value);
        }
        if (error != CL_SUCCESS) return NOT_SUPPORT;
        record(function, {(uint32_t)UP_DIV(r.outputChannels / (mFuseSwiGLU ? 2 : 1), 4) * 64, (uint32_t)rows, 1},
               {64, 1, 1});
        return NO_ERROR;
    }
    auto gemm = kernel(vectorGemm ? "indexed_linear_gemm_vec" : "indexed_linear_gemm");
    if (vectorGemm && (!gemm || runtime->getMaxWorkGroupSize(gemm) < 128)) {
        vectorGemm = false;
        options = buildOptions();
        gemm = kernel("indexed_linear_gemm");
    }
    if (tileM == 32 && (!gemm || runtime->getMaxWorkGroupSize(gemm) < 128)) {
        tileM = 8;
        tileN = 32;
        localX = 8;
        options = buildOptions();
        gemm = kernel("indexed_linear_gemm");
    }
    if (!gemm || runtime->getMaxWorkGroupSize(gemm) < 64 || runtime->getMaxLocalMem() < 2624)
        return NOT_SUPPORT;
    const int maxTiles = UP_DIV(rows, tileM) + r.experts;
    if (rows > mRowsCapacity) {
        cl_int error = CL_SUCCESS;
        auto allocate = [&](std::shared_ptr<cl::Buffer>& buffer, size_t bytes) {
            cl_int result = CL_SUCCESS;
            buffer.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_WRITE, bytes, nullptr, &result));
            error |= result;
        };
        allocate(mCounts, r.experts * sizeof(int));
        allocate(mOffsets, (r.experts + 1) * sizeof(int));
        allocate(mSortedRows, (size_t)rows * sizeof(int));
        // Reserve for the smallest tile even when this resize selects M=32.
        // A later smaller input can select M=8 and need more tiles than before.
        allocate(mTiles, ((size_t)UP_DIV(rows, 8) + r.experts) * 2 * sizeof(int));
        if (mRouteWeight) {
            const int bytes = backend->getPrecision() == BackendConfig::Precision_Low ? 2 : 4;
            allocate(mRouteTmp, (size_t)rows * r.outputChannels * bytes);
        }
        if (error != CL_SUCCESS) return OUT_OF_MEMORY;
        mRowsCapacity = rows;
    }
    auto clear = kernel("indexed_route_clear");
    auto count = kernel("indexed_route_count");
    auto prefix = kernel("indexed_route_prefix");
    auto scatter = kernel("indexed_route_scatter");
    if (!clear || !count || !prefix || !scatter) return NOT_SUPPORT;
    cl_int error = clear->get().setArg(0, *mCounts);
    error |= clear->get().setArg(1, r.experts);
    error |= count->get().setArg(0, openCLBuffer(inputs[1]));
    error |= count->get().setArg(1, *mCounts);
    error |= count->get().setArg(2, rows);
    error |= count->get().setArg(3, r.experts);
    error |= prefix->get().setArg(0, *mCounts);
    error |= prefix->get().setArg(1, *mOffsets);
    error |= prefix->get().setArg(2, *mTiles);
    error |= prefix->get().setArg(3, r.experts);
    error |= prefix->get().setArg(4, maxTiles);
    error |= scatter->get().setArg(0, openCLBuffer(inputs[1]));
    error |= scatter->get().setArg(1, *mCounts);
    error |= scatter->get().setArg(2, *mOffsets);
    error |= scatter->get().setArg(3, *mSortedRows);
    error |= scatter->get().setArg(4, rows);
    error |= scatter->get().setArg(5, r.experts);
    uint32_t arg = 0;
    error |= gemm->get().setArg(arg++, openCLBuffer(inputs[0]));
    error |= gemm->get().setArg(arg++, openCLBuffer(inputs[1]));
    error |= gemm->get().setArg(arg++, *r.weights);
    error |= gemm->get().setArg(arg++, *r.alpha);
    error |= gemm->get().setArg(arg++, *r.bias);
    error |= gemm->get().setArg(arg++, mRouteWeight ? *mRouteTmp : openCLBuffer(outputs[0]));
    error |= gemm->get().setArg(arg++, *mOffsets);
    error |= gemm->get().setArg(arg++, *mSortedRows);
    error |= gemm->get().setArg(arg++, *mTiles);
    for (int value : {r.inputChannels, r.outputChannels, topk, mInputMode, r.groups, r.groupSize, r.weightStride}) {
        error |= gemm->get().setArg(arg++, value);
    }
    if (error != CL_SUCCESS) return NOT_SUPPORT;
    record(clear, {(uint32_t)ROUND_UP(r.experts, 64), 1, 1}, {64, 1, 1});
    record(count, {(uint32_t)ROUND_UP(rows, 64), 1, 1}, {64, 1, 1});
    record(prefix, {1, 1, 1}, {1, 1, 1});
    record(scatter, {(uint32_t)ROUND_UP(rows, 64), 1, 1}, {64, 1, 1});
    record(gemm, {(uint32_t)UP_DIV(r.outputChannels, tileN) * (uint32_t)localX, (uint32_t)maxTiles * 8, 1},
           {(uint32_t)localX, 8, 1});
    return encodeReduce();
}

#ifdef MNN_EXPERT_STREAMING
ErrorCode IndexedLinearBufExecution::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    const auto& r = *mResource;
    if (!r.pool) {
        return CommonExecution::onExecute(inputs, outputs);
    }
    auto backend = static_cast<OpenCLBackend*>(this->backend());
    if (backend->getRuntime()->pExecutionStatus != NO_ERROR || mUnits.empty()) {
        return NO_EXECUTION;
    }
    auto& queue = backend->getOpenCLRuntime()->commandQueue();
    auto& pool = *r.pool;
    auto& scheduler = *pool.scheduler;
    const auto lease = scheduler.acquireLeaseBlocked();
    struct Guard {
        ExpertScheduler& scheduler;
        ExpertScheduler::Lease lease;
        ~Guard() { scheduler.releaseLease(lease); }
    } guard{scheduler, lease};
    if (pool.unmapFailed) {
        return NO_EXECUTION;
    }
    const int rows = inputs[1]->elementSize();
    std::vector<int> ids(rows);
    if (queue.enqueueReadBuffer(openCLBuffer(inputs[1]), CL_TRUE, 0, rows * sizeof(int), ids.data()) != CL_SUCCESS) {
        return NO_EXECUTION;
    }

    // Group once across all tokens. Each selected expert is read at most once, even with a single slot.
    std::vector<int> experts, head(r.experts, -1), next(rows), mapped(rows, -1);
    int invalid = -1;
    for (int i = 0; i < rows; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= r.experts) {
            next[i] = invalid;
            invalid = i;
            continue;
        }
        if (head[e] < 0) {
            experts.push_back(e);
        }
        next[i] = head[e];
        head[e] = i;
    }
    auto& uploaded = pool.uploaded;
    if (!pool.recordStride && pool.activeBank != r.bank) {
        // Different banks can have different strides in all three buffers.
        std::fill(uploaded.begin(), uploaded.end(), -1);
        pool.activeBank = r.bank;
    }
    const auto& sizes = pool.banks[r.bank].sizes;
    const auto& unit = mUnits.front();
    std::vector<int> offsets(pool.slots.size() + 1), sorted, tiles, slots, misses, pinned;
    size_t begin = 0;
    do {
        const size_t count = std::min(pool.slots.size(), experts.size() - begin);
        ExpertBatch batch{r.bank, count ? experts.data() + begin : nullptr, count};
        pinned.clear();
        scheduler.resolveWave(lease, batch, slots, misses, pinned);
        uint8_t* base = nullptr;
        if (pool.recordStride && !misses.empty()) {
            cl_int err;
#ifdef MNN_OPENCL_SVM_ENABLE
            if (pool.svm) {
                base = static_cast<uint8_t*>(pool.svm.get());
                err = clEnqueueSVMMap(queue.get(), CL_TRUE, CL_MAP_WRITE, base,
                                       pool.recordStride * pool.slots.size(), 0, nullptr, nullptr);
            } else
#endif
            {
                base = static_cast<uint8_t*>(queue.enqueueMapBuffer(*pool.device[0], CL_TRUE, CL_MAP_WRITE, 0,
                    pool.recordStride * pool.slots.size(), nullptr, nullptr, &err));
            }
            if (!base || err != CL_SUCCESS) {
                return OUT_OF_MEMORY;
            }
            // Only the lease owner can fill slots. The reader joins its workers before unmap.
            for (size_t i = 0; i < pool.slots.size(); ++i) {
                auto ptr = base + i * pool.recordStride;
                scheduler.setSlotStorage(int(i), {{ptr, ptr + sizes[0], ptr + sizes[0] + sizes[1]}});
            }
        }
        auto code = scheduler.fillWave(lease, batch, slots, misses, pinned, -1);
        if (base) {
            cl_int status;
#ifdef MNN_OPENCL_SVM_ENABLE
            if (pool.svm) {
                status = clEnqueueSVMUnmap(queue.get(), base, 0, nullptr, nullptr);
            } else
#endif
            {
                status = queue.enqueueUnmapMemObject(*pool.device[0], base);
            }
            if (status != CL_SUCCESS) {
                // fillWave already published these slots. Block reuse by every clone.
                pool.unmapFailed = true;
                return NO_EXECUTION;
            }
        }
        if (code != NO_ERROR) {
            return code;
        }
        sorted.clear();
        tiles.clear();
        cl_int error = CL_SUCCESS;
        auto write = [&](cl::Buffer& dst, size_t offset, size_t bytes, const void* src) {
            if (error == CL_SUCCESS) {
                error = queue.enqueueWriteBuffer(dst, CL_FALSE, offset, bytes, src);
            }
        };
        for (size_t i = 0; i < count; ++i) {
            const int slot = slots[i];
            const int expert = batch.ids[i];
            if (!pool.recordStride && uploaded[slot] != expert) {
                for (int j = 0; j < 3; ++j) {
                    write(*pool.device[j], slot * sizes[j], sizes[j], pool.slots[slot][j]);
                }
                uploaded[slot] = expert;
            }
            for (int row = head[expert]; row >= 0; row = next[row]) {
                mapped[row] = slot;
            }
        }
        if (mStreamTile) {
            // The kernel checks mapped[row] against the tile slot, so invalid rows produce zero.
            for (size_t i = 0; i < std::max<size_t>(count, 1); ++i) {
                const int slot = count ? slots[i] : 0;
                int start = int(sorted.size());
                for (int row = count ? head[batch.ids[i]] : -1; row >= 0; row = next[row]) {
                    sorted.push_back(row);
                }
                while (invalid >= 0) {
                    sorted.push_back(invalid);
                    invalid = next[invalid];
                }
                offsets[slot + 1] = int(sorted.size());
                for (int pos = start; pos < offsets[slot + 1]; pos += mStreamTile) {
                    tiles.push_back(slot);
                    tiles.push_back(pos);
                }
            }
            write(*mOffsets, 0, offsets.size() * sizeof(int), offsets.data());
            write(*mSortedRows, 0, sorted.size() * sizeof(int), sorted.data());
            write(*mTiles, 0, tiles.size() * sizeof(int), tiles.data());
        }
        write(*mSlotIds, 0, rows * sizeof(int), mapped.data());
        const auto global = mStreamTile ? cl::NDRange(unit.globalWorkSize.get()[0], tiles.size() / 2 * 8, 1)
                                        : unit.globalWorkSize;
        if (error == CL_SUCCESS) {
            error = queue.enqueueNDRangeKernel(unit.kernel->get(), cl::NullRange, global, unit.localWorkSize);
        }
        // Always drain outstanding writes, including partial batches, before reusing host storage.
        if (queue.finish() != CL_SUCCESS || error != CL_SUCCESS) {
            pool.activeBank = -1;
            return NO_EXECUTION;
        }
        scheduler.retireBatch(lease, pinned);
        begin += count;
    } while (begin < experts.size());
    if (mRouteWeight) {
        const auto& reduce = mUnits.back();
        if (queue.enqueueNDRangeKernel(reduce.kernel->get(), cl::NullRange, reduce.globalWorkSize,
                                       reduce.localWorkSize) != CL_SUCCESS) {
            return NO_EXECUTION;
        }
    }
    return NO_ERROR;
}
#endif

class IndexedLinearBufCreator : public OpenCLBackend::Creator {
public:
    Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                        const Op* op, Backend* backend) const override {
        // StaticModule preloads resources before shape/type inference. Validate
        // dynamic inputs in onEncode, otherwise the untyped ids force CPU fallback.
        for (auto tensor : inputs) TensorUtils::setTensorSupportPack(tensor, false);
        for (auto tensor : outputs) TensorUtils::setTensorSupportPack(tensor, false);
        OPENCL_CREATOR_CHECK(new IndexedLinearBufExecution(op, backend));
    }
};

REGISTER_OPENCL_OP_CREATOR_TRANSFORMER(IndexedLinearBufCreator, OpType_IndexedLinear, BUFFER);

} // namespace OpenCL
} // namespace MNN
#endif
