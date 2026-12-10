//
//  LinearAttentionBufExecution.cpp
//  MNN
//
//  Created by MNN on 2026/02/12.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "LinearAttentionBufExecution.hpp"
#include "core/MNNFileUtils.h"
#include "core/TensorUtils.hpp"
#include "core/AttentionCommon.hpp"
#include "core/OpCommonUtils.hpp"

namespace MNN {
namespace OpenCL {

static void linearAttentionDims(const Tensor* qkv, int& batch, int& convDim, int& seqLen) {
    if (TensorUtils::getDescribe(qkv)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
        batch = 1;
        seqLen = qkv->length(0);
        convDim = qkv->length(1);
        return;
    }
    batch = qkv->length(0);
    convDim = qkv->length(1);
    seqLen = qkv->length(2);
}

// Uploads a small fp32 constant vector (gate_coef / gate_bias) into a device buffer.
// Kept fp32 regardless of backend precision: the fold coefficients are precision
// sensitive and Metal/CPU keep them fp32 too.
static std::shared_ptr<cl::Buffer> uploadGateFoldConst(OpenCLBackend* backend, const float* data, int size) {
    auto runtime = backend->getOpenCLRuntime();
    const size_t bytes = size * sizeof(float);
    std::shared_ptr<cl::Buffer> buffer(
        new cl::Buffer(runtime->context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bytes));
    cl_int error = CL_SUCCESS;
    auto ptr = runtime->commandQueue().enqueueMapBuffer(*buffer, true, CL_MAP_WRITE, 0, bytes, nullptr, nullptr, &error);
    if (ptr == nullptr || error != CL_SUCCESS) {
        MNN_ERROR("LinearAttention gate fold: map constant buffer failed\n");
        return nullptr;
    }
    ::memcpy(ptr, data, bytes);
    runtime->commandQueue().enqueueUnmapMemObject(*buffer, ptr);
    return buffer;
}

static void addLinearAttentionLayoutOptions(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                            std::set<std::string>& buildOptions, bool gateFold) {
    if (gateFold) {
        buildOptions.emplace("-DGATE_FOLD");
    }
    if (TensorUtils::getDescribe(inputs[0])->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
        buildOptions.emplace("-DQKV_C4");
    }
    if (inputs.size() >= 4 && TensorUtils::getDescribe(inputs[1])->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
        buildOptions.emplace("-DGATE_C4");
    }
    if (inputs.size() >= 4 && TensorUtils::getDescribe(inputs[2])->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
        buildOptions.emplace("-DBETA_C4");
    }
    if (TensorUtils::getDescribe(outputs[0])->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
        buildOptions.emplace("-DOUTPUT_C4");
    }
}

LinearAttentionBufExecution::LinearAttentionBufExecution(const MNN::Op* op, Backend* backend)
    : CommonExecution(backend, op) {
    mOpenCLBackend = static_cast<OpenCLBackend*>(backend);
    mMeta = (KVMeta*)(backend->getMetaPtr());
    mPrefixCacheDir = mOpenCLBackend->getRuntime()->hint().prefixcacheDirPath;
    auto param = op->main_as_LinearAttentionParam();
    mAttentionType = param->attn_type()->str();
    mNumKHeads = param->num_k_heads();
    mNumVHeads = param->num_v_heads();
    mHeadKDim = param->head_k_dim();
    mHeadVDim = param->head_v_dim();
    mUseQKL2Norm = param->use_qk_l2norm();
    // short_conv never touches gate/beta, so the fold is a no-op there.
    mGateFold = param->gate_fold() && mAttentionType != "short_conv";
    if (mGateFold) {
        // The folded graph no longer contains the gate chain, so neither failure
        // below has a fallback: running unfolded would consume the raw `a`
        // projection as the decay gate.
        if (param->gate_coef() == nullptr || param->gate_bias() == nullptr ||
            (int)param->gate_coef()->size() != mNumVHeads || (int)param->gate_bias()->size() != mNumVHeads) {
            MNN_ERROR("LinearAttentionBufExecution: gate_fold set but gate_coef/gate_bias missing or wrong size\n");
            mValid = false;
            return;
        }
        std::vector<float> coef(param->gate_coef()->begin(), param->gate_coef()->end());
        std::vector<float> bias(param->gate_bias()->begin(), param->gate_bias()->end());
        mGateCoefBuf = uploadGateFoldConst(mOpenCLBackend, coef.data(), mNumVHeads);
        mGateBiasBuf = uploadGateFoldConst(mOpenCLBackend, bias.data(), mNumVHeads);
        if (mGateCoefBuf == nullptr || mGateBiasBuf == nullptr) {
            MNN_ERROR("LinearAttentionBufExecution: failed to upload gate_fold constants\n");
            mValid = false;
            return;
        }
    }
    mStateCache.reset(new OpenCLStateCache);
}

ErrorCode LinearAttentionBufExecution::onResize(const std::vector<Tensor*>& inputs,
                                                const std::vector<Tensor*>& outputs) {
    const int weightIndex = linearAttentionWeightIndex(mAttentionType == "short_conv", inputs.size());
    if (weightIndex < 0 || outputs.empty()) {
        return INVALID_VALUE;
    }
    auto qkv = inputs[0];
    int batch = 0, convDim = 0, seqLen = 0;
    linearAttentionDims(qkv, batch, convDim, seqLen);

    // ─── Chunked prefill: fully independent branch ───
    mUseChunkedPrefill = mAttentionType != "short_conv" && seqLen > 1 && mHeadKDim == mHeadVDim;
    if (mUseChunkedPrefill) {
        return onResizeChunkedPrefill(inputs, outputs);
    }

    int H = mNumVHeads;
    int dk = mHeadKDim;
    int dv = mHeadVDim;
    int K_conv = inputs[weightIndex]->length(2);
    int convStateSize = K_conv - 1;
    int key_dim = mNumKHeads * dk;
    int val_dim = mNumVHeads * dv;
    int gqa_factor = (mNumVHeads > mNumKHeads) ? (mNumVHeads / mNumKHeads) : 1;
    float qScale = 1.0f / sqrt((float)dk);
    int convChannels = mAttentionType == "short_conv" ? mHeadVDim : convDim;
    bool needRecurrentState = mAttentionType != "short_conv";

    auto runtime = mOpenCLBackend->getOpenCLRuntime();

    // ─── Persistent state buffers (STATIC): allocate once, shared via onClone ───
    int bytesPerElement = mOpenCLBackend->fpBytes();
    const bool needRecurrentStateInit = needRecurrentState && mStateCache->mRecurrentState.get() == nullptr;
    const bool needConvStateInit = mStateCache->mConvState.get() == nullptr;
    if (needRecurrentStateInit || needConvStateInit) {
        // First time: allocate and zero-initialize
        bool success = true;
        if (needRecurrentStateInit) {
            int rnnSize = batch * H * dk * dv;
            mStateCache->mRecurrentState.reset(Tensor::createDevice<float>({rnnSize}));
            success = backend()->onAcquireBuffer(mStateCache->mRecurrentState.get(), Backend::STATIC);
            if (!success)
                return OUT_OF_MEMORY;
            cl_int res;
            int bufferBytes = rnnSize * bytesPerElement;
            void* mapPtr =
                runtime->commandQueue().enqueueMapBuffer(openCLBuffer(mStateCache->mRecurrentState.get()), true,
                                                         CL_MAP_WRITE, 0, bufferBytes, nullptr, nullptr, &res);
            if (mapPtr != nullptr && res == CL_SUCCESS) {
                ::memset(mapPtr, 0, bufferBytes);
                runtime->commandQueue().enqueueUnmapMemObject(openCLBuffer(mStateCache->mRecurrentState.get()), mapPtr);
            }
        }

        if (needConvStateInit) {
            int convStateTotal = ALIMAX(batch * convChannels * convStateSize, 1);
            mStateCache->mConvState.reset(Tensor::createDevice<float>({convStateTotal}));
            success &= backend()->onAcquireBuffer(mStateCache->mConvState.get(), Backend::STATIC);
            if (!success)
                return OUT_OF_MEMORY;

            cl_int res;
            int bufferBytes = convStateTotal * bytesPerElement;
            void* mapPtr =
                runtime->commandQueue().enqueueMapBuffer(openCLBuffer(mStateCache->mConvState.get()), true,
                                                         CL_MAP_WRITE, 0, bufferBytes, nullptr, nullptr, &res);
            if (mapPtr != nullptr && res == CL_SUCCESS) {
                ::memset(mapPtr, 0, bufferBytes);
                runtime->commandQueue().enqueueUnmapMemObject(openCLBuffer(mStateCache->mConvState.get()), mapPtr);
            }
        }
    } else if (seqLen > 1) {
        // Prefill: reset state for new sequence, UNLESS:
        // 1. Loading from prefix cache (PendingRead), or
        // 2. Reusing KV from previous inference (reuse_kv=true, i.e. previous != remove)
        bool loadingFromDisk =
            (mMeta != nullptr && mMeta->file_flag == KVMeta::PendingRead && mMeta->file_name.size() > 0);
        bool reusingKV = (mMeta != nullptr && mMeta->previous != mMeta->remove);
        if (!loadingFromDisk && !reusingKV) {
            if (mStateCache->mRecurrentState.get() != nullptr) {
                cl_int res;
                int bufferBytes = mStateCache->mRecurrentState->elementSize() * bytesPerElement;
                void* mapPtr =
                    runtime->commandQueue().enqueueMapBuffer(openCLBuffer(mStateCache->mRecurrentState.get()), true,
                                                             CL_MAP_WRITE, 0, bufferBytes, nullptr, nullptr, &res);
                if (mapPtr != nullptr && res == CL_SUCCESS) {
                    ::memset(mapPtr, 0, bufferBytes);
                    runtime->commandQueue().enqueueUnmapMemObject(openCLBuffer(mStateCache->mRecurrentState.get()),
                                                                  mapPtr);
                }
            }
            if (mStateCache->mConvState.get() != nullptr) {
                cl_int res;
                int bufferBytes = mStateCache->mConvState->elementSize() * bytesPerElement;
                void* mapPtr =
                    runtime->commandQueue().enqueueMapBuffer(openCLBuffer(mStateCache->mConvState.get()), true,
                                                             CL_MAP_WRITE, 0, bufferBytes, nullptr, nullptr, &res);
                if (mapPtr != nullptr && res == CL_SUCCESS) {
                    ::memset(mapPtr, 0, bufferBytes);
                    runtime->commandQueue().enqueueUnmapMemObject(openCLBuffer(mStateCache->mConvState.get()), mapPtr);
                }
            }
        }
    }
    // Decode (seqLen == 1): keep existing state untouched

    // Allocate temporary conv output buffer
    mConvOut.reset(Tensor::createDevice<float>({batch * convChannels * seqLen}));
    mOpenCLBackend->onAcquireBuffer(mConvOut.get(), Backend::DYNAMIC);
    mOpenCLBackend->onReleaseBuffer(mConvOut.get(), Backend::DYNAMIC);

    // Build kernels
    std::set<std::string> buildOptions;
    int local_size = 16;
    buildOptions.emplace("-DLOCAL_SIZE=" + std::to_string(local_size));
    buildOptions.emplace("-DK_SIZE=" + std::to_string(dk));
    addLinearAttentionLayoutOptions(inputs, outputs, buildOptions, mGateFold);

    if (mAttentionType == "short_conv") {
        int total = batch * mHeadVDim * seqLen;
        mKernelShortConv = runtime->buildKernel("linear_attention_buf", "linear_attn_short_conv_nosilu", buildOptions,
                                                mOpenCLBackend->getPrecision());
        OPENCL_CHECK_KERNEL(mKernelShortConv);
        mGWSShortConv = {(uint32_t)total, 1, 1};
        auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelShortConv));
        uint32_t localSize = std::min(maxWorkGroupSize, (uint32_t)256);
        localSize = std::min(localSize, (uint32_t)total);
        mLWSShortConv = {localSize, 1, 1};

        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernelShortConv->get().setArg(idx++, total);
        ret |= mKernelShortConv->get().setArg(idx++, openCLBuffer(inputs[0]));
        ret |= mKernelShortConv->get().setArg(idx++, openCLBuffer(mStateCache->mConvState.get()));
        ret |= mKernelShortConv->get().setArg(idx++, openCLBuffer(inputs[weightIndex]));
        ret |= mKernelShortConv->get().setArg(idx++, openCLBuffer(mConvOut.get()));
        ret |= mKernelShortConv->get().setArg(idx++, batch);
        ret |= mKernelShortConv->get().setArg(idx++, convDim);
        ret |= mKernelShortConv->get().setArg(idx++, seqLen);
        ret |= mKernelShortConv->get().setArg(idx++, K_conv);
        ret |= mKernelShortConv->get().setArg(idx++, convStateSize);
        ret |= mKernelShortConv->get().setArg(idx++, mHeadVDim);
        MNN_CHECK_CL_SUCCESS(ret, "setArg linear_attn_short_conv_nosilu");

        if (convStateSize > 0) {
            int stateTotal = batch * mHeadVDim * convStateSize;
            mKernelShortConvStateUpdate =
                runtime->buildKernel("linear_attention_buf", "linear_attn_short_conv_state_update", buildOptions,
                                     mOpenCLBackend->getPrecision());
            OPENCL_CHECK_KERNEL(mKernelShortConvStateUpdate);
            mGWSShortConvStateUpdate = {(uint32_t)stateTotal, 1, 1};
            maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelShortConvStateUpdate));
            uint32_t stateLocalSize = std::min(maxWorkGroupSize, (uint32_t)256);
            stateLocalSize = std::min(stateLocalSize, (uint32_t)stateTotal);
            mLWSShortConvStateUpdate = {stateLocalSize, 1, 1};

            idx = 0;
            ret = CL_SUCCESS;
            ret |= mKernelShortConvStateUpdate->get().setArg(idx++, stateTotal);
            ret |= mKernelShortConvStateUpdate->get().setArg(idx++, openCLBuffer(inputs[0]));
            ret |= mKernelShortConvStateUpdate->get().setArg(idx++, openCLBuffer(mStateCache->mConvState.get()));
            ret |= mKernelShortConvStateUpdate->get().setArg(idx++, batch);
            ret |= mKernelShortConvStateUpdate->get().setArg(idx++, convDim);
            ret |= mKernelShortConvStateUpdate->get().setArg(idx++, seqLen);
            ret |= mKernelShortConvStateUpdate->get().setArg(idx++, convStateSize);
            ret |= mKernelShortConvStateUpdate->get().setArg(idx++, mHeadVDim);
            MNN_CHECK_CL_SUCCESS(ret, "setArg linear_attn_short_conv_state_update");
        }

        mKernelShortConvOutput = runtime->buildKernel("linear_attention_buf", "linear_attn_short_conv_output",
                                                      buildOptions, mOpenCLBackend->getPrecision());
        OPENCL_CHECK_KERNEL(mKernelShortConvOutput);
        mGWSShortConvOutput = {(uint32_t)total, 1, 1};
        maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelShortConvOutput));
        uint32_t outputLocalSize = std::min(maxWorkGroupSize, (uint32_t)256);
        outputLocalSize = std::min(outputLocalSize, (uint32_t)total);
        mLWSShortConvOutput = {outputLocalSize, 1, 1};
        idx = 0;
        ret = CL_SUCCESS;
        ret |= mKernelShortConvOutput->get().setArg(idx++, total);
        ret |= mKernelShortConvOutput->get().setArg(idx++, openCLBuffer(inputs[0]));
        ret |= mKernelShortConvOutput->get().setArg(idx++, openCLBuffer(mConvOut.get()));
        ret |= mKernelShortConvOutput->get().setArg(idx++, openCLBuffer(outputs[0]));
        ret |= mKernelShortConvOutput->get().setArg(idx++, batch);
        ret |= mKernelShortConvOutput->get().setArg(idx++, convDim);
        ret |= mKernelShortConvOutput->get().setArg(idx++, seqLen);
        ret |= mKernelShortConvOutput->get().setArg(idx++, mHeadVDim);
        MNN_CHECK_CL_SUCCESS(ret, "setArg linear_attn_short_conv_output");

        mGWSShortConv[0] = ROUND_UP(mGWSShortConv[0], mLWSShortConv[0]);
        if (convStateSize > 0) {
            mGWSShortConvStateUpdate[0] = ROUND_UP(mGWSShortConvStateUpdate[0], mLWSShortConvStateUpdate[0]);
        }
        mGWSShortConvOutput[0] = ROUND_UP(mGWSShortConvOutput[0], mLWSShortConvOutput[0]);
        mOpenCLBackend->startRecord(mRecording);
        mOpenCLBackend->recordKernel3d(mKernelShortConv, mGWSShortConv, mLWSShortConv);
        if (convStateSize > 0) {
            mOpenCLBackend->recordKernel3d(mKernelShortConvStateUpdate, mGWSShortConvStateUpdate,
                                           mLWSShortConvStateUpdate);
        }
        mOpenCLBackend->recordKernel3d(mKernelShortConvOutput, mGWSShortConvOutput, mLWSShortConvOutput);
        mOpenCLBackend->endRecord(mRecording);
        return NO_ERROR;
    }

    // Kernel 1: Conv1D + SiLU
    mKernelConvSilu = runtime->buildKernel("linear_attention_buf", "linear_attn_conv_silu", buildOptions,
                                           mOpenCLBackend->getPrecision());
    OPENCL_CHECK_KERNEL(mKernelConvSilu);

    int totalConvSilu = batch * convDim * seqLen;
    mGWSConvSilu = {(uint32_t)totalConvSilu, 1, 1};
    auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelConvSilu));
    uint32_t lwsConv = std::min(maxWorkGroupSize, (uint32_t)256);
    lwsConv = std::min(lwsConv, (uint32_t)totalConvSilu);
    mLWSConvSilu = {lwsConv, 1, 1};

    // Kernel 2: Conv state update
    if (convStateSize > 0) {
        mKernelConvStateUpdate = runtime->buildKernel("linear_attention_buf", "linear_attn_conv_state_update",
                                                      buildOptions, mOpenCLBackend->getPrecision());
        OPENCL_CHECK_KERNEL(mKernelConvStateUpdate);

        int totalConvUpdate = batch * convDim * convStateSize;
        mGWSConvStateUpdate = {(uint32_t)totalConvUpdate, 1, 1};
        maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelConvStateUpdate));
        uint32_t lwsUpdate = std::min(maxWorkGroupSize, (uint32_t)256);
        lwsUpdate = std::min(lwsUpdate, (uint32_t)totalConvUpdate);
        mLWSConvStateUpdate = {lwsUpdate, 1, 1};
    }

    // Kernel 3: Gated Delta Rule
    auto gateDeltaRuleBuildOptions = buildOptions;
    if (seqLen == 1) {
        gateDeltaRuleBuildOptions.emplace("-DDECODE_PHASE");
    }
    mKernelGatedDeltaRule = runtime->buildKernel("linear_attention_buf", "linear_attn_gated_delta_rule",
                                                 gateDeltaRuleBuildOptions, mOpenCLBackend->getPrecision());
    OPENCL_CHECK_KERNEL(mKernelGatedDeltaRule);

    // Set kernel arguments
    // Kernel 1: conv_silu
    {
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernelConvSilu->get().setArg(idx++, totalConvSilu);
        ret |= mKernelConvSilu->get().setArg(idx++, openCLBuffer(inputs[0]));                     // qkv
        ret |= mKernelConvSilu->get().setArg(idx++, openCLBuffer(mStateCache->mConvState.get())); // conv_state
        ret |= mKernelConvSilu->get().setArg(idx++, openCLBuffer(inputs[3]));                     // conv_weight
        ret |= mKernelConvSilu->get().setArg(idx++, openCLBuffer(mConvOut.get()));                // conv_out
        ret |= mKernelConvSilu->get().setArg(idx++, batch);
        ret |= mKernelConvSilu->get().setArg(idx++, convDim);
        ret |= mKernelConvSilu->get().setArg(idx++, seqLen);
        ret |= mKernelConvSilu->get().setArg(idx++, K_conv);
        ret |= mKernelConvSilu->get().setArg(idx++, convStateSize);
        MNN_CHECK_CL_SUCCESS(ret, "setArg linear_attn_conv_silu");
    }

    // Kernel 2: conv_state_update
    if (convStateSize > 0) {
        int totalConvUpdate = batch * convDim * convStateSize;
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernelConvStateUpdate->get().setArg(idx++, totalConvUpdate);
        ret |= mKernelConvStateUpdate->get().setArg(idx++, openCLBuffer(inputs[0]));                     // qkv
        ret |= mKernelConvStateUpdate->get().setArg(idx++, openCLBuffer(mStateCache->mConvState.get())); // conv_state
        ret |= mKernelConvStateUpdate->get().setArg(idx++, batch);
        ret |= mKernelConvStateUpdate->get().setArg(idx++, convDim);
        ret |= mKernelConvStateUpdate->get().setArg(idx++, seqLen);
        ret |= mKernelConvStateUpdate->get().setArg(idx++, convStateSize);
        MNN_CHECK_CL_SUCCESS(ret, "setArg linear_attn_conv_state_update");
    }

    // Kernel 2.5: l2
    if (mUseQKL2Norm) {
        auto l2BuildOptions = buildOptions;
        if (seqLen > 1) {
            l2BuildOptions.emplace("-DUSE_VEC");
        }
        mKernell2Norm =
            runtime->buildKernel("linear_attention_buf", "l2_norm", l2BuildOptions, mOpenCLBackend->getPrecision());
        OPENCL_CHECK_KERNEL(mKernell2Norm);

        mGWSl2Norm = {(uint32_t)dk, (uint32_t)(mNumKHeads * UP_DIV(seqLen, 4)), (uint32_t)(batch * 2)};
        mLWSl2Norm = {(uint32_t)dk, 1, 1};
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernell2Norm->get().setArg(idx++, openCLBuffer(mConvOut.get())); // conv_out
        ret |= mKernell2Norm->get().setArg(idx++, openCLBuffer(mConvOut.get())); // conv_out
        ret |= mKernell2Norm->get().setArg(idx++, convDim);
        ret |= mKernell2Norm->get().setArg(idx++, dk);
        ret |= mKernell2Norm->get().setArg(idx++, 1);
        ret |= mKernell2Norm->get().setArg(idx++, key_dim);
        ret |= mKernell2Norm->get().setArg(idx++, seqLen);
        MNN_CHECK_CL_SUCCESS(ret, "setArg l2 norm");
    }

    // Kernel 3: gated_delta_rule
    {
        mGWSGatedDeltaRule = {(uint32_t)local_size, (uint32_t)UP_DIV(dv, 4) * H * batch};
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, openCLBuffer(mConvOut.get())); // conv_out
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, openCLBuffer(inputs[1]));      // gate
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, openCLBuffer(inputs[2]));      // beta
        ret |= mKernelGatedDeltaRule->get().setArg(
            idx++, openCLBuffer(mStateCache->mRecurrentState.get()));                // recurrent_state id = 6
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, openCLBuffer(outputs[0])); // attn_out
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, batch);
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, convDim);
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, seqLen);
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, mNumKHeads);
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, mNumVHeads);
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, dk);
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, dv);
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, key_dim);
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, val_dim);
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, gqa_factor);
        ret |= mKernelGatedDeltaRule->get().setArg(idx++, qScale);
        if (mGateFold) {
            ret |= mKernelGatedDeltaRule->get().setArg(idx++, *mGateCoefBuf);
            ret |= mKernelGatedDeltaRule->get().setArg(idx++, *mGateBiasBuf);
        }
        MNN_CHECK_CL_SUCCESS(ret, "setArg linear_attn_gated_delta_rule");
        maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelGatedDeltaRule));
        mLWSGatedDeltaRule = {(uint32_t)local_size, 1};
    }

    // Round up global work sizes to multiples of local work sizes
    mGWSConvSilu[0] = ROUND_UP(mGWSConvSilu[0], mLWSConvSilu[0]);
    if (convStateSize > 0) {
        mGWSConvStateUpdate[0] = ROUND_UP(mGWSConvStateUpdate[0], mLWSConvStateUpdate[0]);
    }
    mGWSGatedDeltaRule[0] = ROUND_UP(mGWSGatedDeltaRule[0], mLWSGatedDeltaRule[0]);

    // Record kernels for queue recording optimization
    mOpenCLBackend->startRecord(mRecording);
    mOpenCLBackend->recordKernel3d(mKernelConvSilu, mGWSConvSilu, mLWSConvSilu);
    if (convStateSize > 0) {
        mOpenCLBackend->recordKernel3d(mKernelConvStateUpdate, mGWSConvStateUpdate, mLWSConvStateUpdate);
    }
    if (mUseQKL2Norm) {
        mOpenCLBackend->recordKernel3d(mKernell2Norm, mGWSl2Norm, mLWSl2Norm);
    }
    mOpenCLBackend->recordKernel2d(mKernelGatedDeltaRule, mGWSGatedDeltaRule, mLWSGatedDeltaRule);
    mOpenCLBackend->endRecord(mRecording);

    return NO_ERROR;
}

ErrorCode LinearAttentionBufExecution::onResizeChunkedPrefill(const std::vector<Tensor*>& inputs,
                                                              const std::vector<Tensor*>& outputs) {
    auto qkv = inputs[0];
    int batch = 0, convDim = 0, seqLen = 0;
    linearAttentionDims(qkv, batch, convDim, seqLen);

    int H = mNumVHeads;
    int dk = mHeadKDim;
    int dv = mHeadVDim;
    int K_conv = inputs[3]->length(2);
    int convStateSize = K_conv - 1;
    int key_dim = mNumKHeads * dk;
    int gqa_factor = (mNumVHeads > mNumKHeads) ? (mNumVHeads / mNumKHeads) : 1;
    float qScale = 1.0f / sqrt((float)dk);

    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    int bytesPerElement = mOpenCLBackend->fpBytes();

    // ─── Persistent state buffers (STATIC): allocate once, shared via onClone ───
    const bool needRecurrentStateInit = mStateCache->mRecurrentState.get() == nullptr;
    const bool needConvStateInit = mStateCache->mConvState.get() == nullptr;
    if (needRecurrentStateInit || needConvStateInit) {
        int rnnSize = batch * H * dk * dv;
        bool success = true;
        if (needRecurrentStateInit) {
            mStateCache->mRecurrentState.reset(Tensor::createDevice<float>({rnnSize}));
            success = backend()->onAcquireBuffer(mStateCache->mRecurrentState.get(), Backend::STATIC);
            if (!success)
                return OUT_OF_MEMORY;
            cl_int res;
            int bufferBytes = rnnSize * bytesPerElement;
            void* mapPtr =
                runtime->commandQueue().enqueueMapBuffer(openCLBuffer(mStateCache->mRecurrentState.get()), true,
                                                         CL_MAP_WRITE, 0, bufferBytes, nullptr, nullptr, &res);
            if (mapPtr != nullptr && res == CL_SUCCESS) {
                ::memset(mapPtr, 0, bufferBytes);
                runtime->commandQueue().enqueueUnmapMemObject(openCLBuffer(mStateCache->mRecurrentState.get()), mapPtr);
            }
        }

        if (needConvStateInit) {
            int convStateTotal = ALIMAX(batch * convDim * convStateSize, 1);
            mStateCache->mConvState.reset(Tensor::createDevice<float>({convStateTotal}));
            success &= backend()->onAcquireBuffer(mStateCache->mConvState.get(), Backend::STATIC);
            if (!success)
                return OUT_OF_MEMORY;

            cl_int res;
            int bufferBytes = convStateTotal * bytesPerElement;
            void* mapPtr =
                runtime->commandQueue().enqueueMapBuffer(openCLBuffer(mStateCache->mConvState.get()), true,
                                                         CL_MAP_WRITE, 0, bufferBytes, nullptr, nullptr, &res);
            if (mapPtr != nullptr && res == CL_SUCCESS) {
                ::memset(mapPtr, 0, bufferBytes);
                runtime->commandQueue().enqueueUnmapMemObject(openCLBuffer(mStateCache->mConvState.get()), mapPtr);
            }
        }
    } else {
        // Prefill (seqLen > 1): reset state for new sequence
        {
            cl_int res;
            int bufferBytes = mStateCache->mRecurrentState->elementSize() * bytesPerElement;
            void* mapPtr =
                runtime->commandQueue().enqueueMapBuffer(openCLBuffer(mStateCache->mRecurrentState.get()), true,
                                                         CL_MAP_WRITE, 0, bufferBytes, nullptr, nullptr, &res);
            if (mapPtr != nullptr && res == CL_SUCCESS) {
                ::memset(mapPtr, 0, bufferBytes);
                runtime->commandQueue().enqueueUnmapMemObject(openCLBuffer(mStateCache->mRecurrentState.get()), mapPtr);
            }
        }
        if (mStateCache->mConvState.get() != nullptr) {
            cl_int res;
            int bufferBytes = mStateCache->mConvState->elementSize() * bytesPerElement;
            void* mapPtr =
                runtime->commandQueue().enqueueMapBuffer(openCLBuffer(mStateCache->mConvState.get()), true,
                                                         CL_MAP_WRITE, 0, bufferBytes, nullptr, nullptr, &res);
            if (mapPtr != nullptr && res == CL_SUCCESS) {
                ::memset(mapPtr, 0, bufferBytes);
                runtime->commandQueue().enqueueUnmapMemObject(openCLBuffer(mStateCache->mConvState.get()), mapPtr);
            }
        }
    }

    if (mStateCache->mRecurrentStateTune.get() == nullptr) {
        int rnnSize = batch * H * dk * dv;
        mStateCache->mRecurrentStateTune.reset(Tensor::createDevice<float>({rnnSize}));
    }

    // ─── Allocate temporary buffers ───
    // IMPORTANT: All DYNAMIC buffers that are used together during execution must have
    // overlapping lifetimes (acquire all before releasing any) to prevent the memory
    // planner from aliasing them. mConvOutPrefill is read by C2-C5 and C7 concurrently
    // with chunk buffers, so they must all be alive simultaneously.
    mConvOutPrefill.reset(Tensor::createDevice<float>({batch * convDim * seqLen}));
    mOpenCLBackend->onAcquireBuffer(mStateCache->mRecurrentStateTune.get(), Backend::DYNAMIC);
    mOpenCLBackend->onReleaseBuffer(mStateCache->mRecurrentStateTune.get(), Backend::DYNAMIC);

    int chunkSize = mChunkSize;
    int numChunks = UP_DIV(seqLen, chunkSize);
    mNumChunks = numChunks;

    // Allocate intermediate buffers
    // Critical buffers use float32 for precision (allocate 2x elements in half mode to get 4N bytes = N floats)
    // Non-critical buffers use FLOAT (matches onAcquireBuffer precision)
    int fpBytes = mOpenCLBackend->fpBytes();
    auto f32Elems = [fpBytes](int n) { return (n * 4 + fpBytes - 1) / fpBytes; };
    mGCumsumBuf.reset(Tensor::createDevice<float>({f32Elems(batch * H * numChunks * chunkSize)}));
    mAttnMatrixBuf.reset(Tensor::createDevice<float>({f32Elems(batch * H * numChunks * chunkSize * chunkSize)}));
    mVCorrectedBuf.reset(Tensor::createDevice<float>({f32Elems(batch * H * numChunks * chunkSize * dv)}));
    mKCumdecayBuf.reset(Tensor::createDevice<float>({f32Elems(batch * H * numChunks * chunkSize * dk)}));
    mVNewBuf.reset(Tensor::createDevice<float>({f32Elems(batch * H * chunkSize * dv)}));
    // Acquire all buffers used concurrently during execution BEFORE releasing any
    mOpenCLBackend->onAcquireBuffer(mConvOutPrefill.get(), Backend::DYNAMIC);
    mOpenCLBackend->onAcquireBuffer(mGCumsumBuf.get(), Backend::DYNAMIC);
    mOpenCLBackend->onAcquireBuffer(mAttnMatrixBuf.get(), Backend::DYNAMIC);
    mOpenCLBackend->onAcquireBuffer(mVCorrectedBuf.get(), Backend::DYNAMIC);
    mOpenCLBackend->onAcquireBuffer(mKCumdecayBuf.get(), Backend::DYNAMIC);
    mOpenCLBackend->onAcquireBuffer(mVNewBuf.get(), Backend::DYNAMIC);
    // Release all together — planner now sees overlapping lifetimes, no aliasing
    mOpenCLBackend->onReleaseBuffer(mConvOutPrefill.get(), Backend::DYNAMIC);
    mOpenCLBackend->onReleaseBuffer(mGCumsumBuf.get(), Backend::DYNAMIC);
    mOpenCLBackend->onReleaseBuffer(mAttnMatrixBuf.get(), Backend::DYNAMIC);
    mOpenCLBackend->onReleaseBuffer(mVCorrectedBuf.get(), Backend::DYNAMIC);
    mOpenCLBackend->onReleaseBuffer(mKCumdecayBuf.get(), Backend::DYNAMIC);
    mOpenCLBackend->onReleaseBuffer(mVNewBuf.get(), Backend::DYNAMIC);

    // ─── Build common kernels for prefill ───
    std::set<std::string> buildOptions;

    int local_size = 16;
    buildOptions.emplace("-DLOCAL_SIZE=" + std::to_string(local_size));
    buildOptions.emplace("-DK_SIZE=" + std::to_string(dk));
    addLinearAttentionLayoutOptions(inputs, outputs, buildOptions, mGateFold);
    // Conv1D + SiLU
    mKernelConvSiluPrefill = runtime->buildKernel("linear_attention_buf", "linear_attn_conv_silu", buildOptions,
                                                  mOpenCLBackend->getPrecision());
    OPENCL_CHECK_KERNEL(mKernelConvSiluPrefill);
    int totalConvSilu = batch * convDim * seqLen;
    mGWSConvSiluPrefill = {(uint32_t)totalConvSilu, 1, 1};
    {
        auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelConvSiluPrefill));
        uint32_t lwsConv = std::min(maxWorkGroupSize, (uint32_t)256);
        lwsConv = std::min(lwsConv, (uint32_t)totalConvSilu);
        mLWSConvSiluPrefill = {lwsConv, 1, 1};
    }
    {
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernelConvSiluPrefill->get().setArg(idx++, totalConvSilu);
        ret |= mKernelConvSiluPrefill->get().setArg(idx++, openCLBuffer(inputs[0]));
        ret |= mKernelConvSiluPrefill->get().setArg(idx++, openCLBuffer(mStateCache->mConvState.get()));
        ret |= mKernelConvSiluPrefill->get().setArg(idx++, openCLBuffer(inputs[3]));
        ret |= mKernelConvSiluPrefill->get().setArg(idx++, openCLBuffer(mConvOutPrefill.get()));
        ret |= mKernelConvSiluPrefill->get().setArg(idx++, batch);
        ret |= mKernelConvSiluPrefill->get().setArg(idx++, convDim);
        ret |= mKernelConvSiluPrefill->get().setArg(idx++, seqLen);
        ret |= mKernelConvSiluPrefill->get().setArg(idx++, K_conv);
        ret |= mKernelConvSiluPrefill->get().setArg(idx++, convStateSize);
        MNN_CHECK_CL_SUCCESS(ret, "setArg linear_attn_conv_silu (prefill)");
    }
    mGWSConvSiluPrefill[0] = ROUND_UP(mGWSConvSiluPrefill[0], mLWSConvSiluPrefill[0]);

    // Conv state update
    if (convStateSize > 0) {
        mKernelConvStateUpdatePrefill = runtime->buildKernel("linear_attention_buf", "linear_attn_conv_state_update",
                                                             buildOptions, mOpenCLBackend->getPrecision());
        OPENCL_CHECK_KERNEL(mKernelConvStateUpdatePrefill);
        int totalConvUpdate = batch * convDim * convStateSize;
        mGWSConvStateUpdatePrefill = {(uint32_t)totalConvUpdate, 1, 1};
        {
            auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelConvStateUpdatePrefill));
            uint32_t lwsUpdate = std::min(maxWorkGroupSize, (uint32_t)256);
            lwsUpdate = std::min(lwsUpdate, (uint32_t)totalConvUpdate);
            mLWSConvStateUpdatePrefill = {lwsUpdate, 1, 1};
        }
        {
            uint32_t idx = 0;
            cl_int ret = CL_SUCCESS;
            ret |= mKernelConvStateUpdatePrefill->get().setArg(idx++, totalConvUpdate);
            ret |= mKernelConvStateUpdatePrefill->get().setArg(idx++, openCLBuffer(inputs[0]));
            ret |= mKernelConvStateUpdatePrefill->get().setArg(idx++, openCLBuffer(mStateCache->mConvState.get()));
            ret |= mKernelConvStateUpdatePrefill->get().setArg(idx++, batch);
            ret |= mKernelConvStateUpdatePrefill->get().setArg(idx++, convDim);
            ret |= mKernelConvStateUpdatePrefill->get().setArg(idx++, seqLen);
            ret |= mKernelConvStateUpdatePrefill->get().setArg(idx++, convStateSize);
            MNN_CHECK_CL_SUCCESS(ret, "setArg linear_attn_conv_state_update (prefill)");
        }
        mGWSConvStateUpdatePrefill[0] = ROUND_UP(mGWSConvStateUpdatePrefill[0], mLWSConvStateUpdatePrefill[0]);
    }

    // L2 norm
    if (mUseQKL2Norm) {
        auto l2BuildOptions = buildOptions;
        l2BuildOptions.emplace("-DUSE_VEC");
        mKernell2NormPrefill =
            runtime->buildKernel("linear_attention_buf", "l2_norm", l2BuildOptions, mOpenCLBackend->getPrecision());
        OPENCL_CHECK_KERNEL(mKernell2NormPrefill);
        mGWSl2NormPrefill = {(uint32_t)dk, (uint32_t)(mNumKHeads * UP_DIV(seqLen, 4)), (uint32_t)(batch * 2)};
        mLWSl2NormPrefill = {(uint32_t)dk, 1, 1};
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernell2NormPrefill->get().setArg(idx++, openCLBuffer(mConvOutPrefill.get()));
        ret |= mKernell2NormPrefill->get().setArg(idx++, openCLBuffer(mConvOutPrefill.get()));
        ret |= mKernell2NormPrefill->get().setArg(idx++, convDim);
        ret |= mKernell2NormPrefill->get().setArg(idx++, dk);
        ret |= mKernell2NormPrefill->get().setArg(idx++, 1);
        ret |= mKernell2NormPrefill->get().setArg(idx++, key_dim);
        ret |= mKernell2NormPrefill->get().setArg(idx++, seqLen);
        MNN_CHECK_CL_SUCCESS(ret, "setArg l2 norm (prefill)");
    }

    // ─── Build chunked prefill kernels ───
    std::set<std::string> chunkOpts = buildOptions;
    chunkOpts.emplace("-DCHUNK_PREFILL");
    chunkOpts.emplace("-DCHUNK_SIZE=" + std::to_string(chunkSize));

    // C1: chunk_g_cumsum
    mKernelChunkGCumsum =
        runtime->buildKernel("linear_attention_buf", "chunk_g_cumsum", chunkOpts, mOpenCLBackend->getPrecision());
    OPENCL_CHECK_KERNEL(mKernelChunkGCumsum);
    mGWSChunkGCumsum = {(uint32_t)H, (uint32_t)numChunks, (uint32_t)batch};
    mLWSChunkGCumsum = {1, 1, 1};
    {
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernelChunkGCumsum->get().setArg(idx++, openCLBuffer(inputs[1]));         // gate
        ret |= mKernelChunkGCumsum->get().setArg(idx++, openCLBuffer(mGCumsumBuf.get())); // g_cumsum
        ret |= mKernelChunkGCumsum->get().setArg(idx++, H);
        ret |= mKernelChunkGCumsum->get().setArg(idx++, seqLen);
        ret |= mKernelChunkGCumsum->get().setArg(idx++, numChunks);
        if (mGateFold) {
            ret |= mKernelChunkGCumsum->get().setArg(idx++, *mGateCoefBuf);
            ret |= mKernelChunkGCumsum->get().setArg(idx++, *mGateBiasBuf);
        }
        MNN_CHECK_CL_SUCCESS(ret, "setArg chunk_g_cumsum");
    }

    {
        {
            // C2: chunk_build_neumann_attn
            mKernelChunkNeumannAttn0 = runtime->buildKernel("linear_attention_buf", "chunk_build_neumann_attn_step0",
                                                            chunkOpts, mOpenCLBackend->getPrecision());
            OPENCL_CHECK_KERNEL(mKernelChunkNeumannAttn0);
            mGWSChunkNeumannAttn0 = {(uint32_t)chunkSize * chunkSize, (uint32_t)(H * numChunks), (uint32_t)batch};
            uint32_t idx = 0;
            cl_int ret = CL_SUCCESS;
            ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, openCLBuffer(mConvOutPrefill.get()));
            ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, openCLBuffer(inputs[2])); // beta
            ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, openCLBuffer(mGCumsumBuf.get()));
            ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, openCLBuffer(mAttnMatrixBuf.get()));
            ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, batch);
            ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, convDim);
            ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, seqLen);
            ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, H);
            ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, dk);
            ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, key_dim);
            ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, gqa_factor);
            ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, numChunks);
            if (mGateFold) {
                ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, *mGateCoefBuf);
                ret |= mKernelChunkNeumannAttn0->get().setArg(idx++, *mGateBiasBuf);
            }
            MNN_CHECK_CL_SUCCESS(ret, "setArg chunk_build_neumann_attn_step0");
            auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelChunkNeumannAttn0));
            mLWSChunkNeumannAttn0 =
                localWS3DDefault(mGWSChunkNeumannAttn0, maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(),
                                 "chunk_build_neumann_attn_step0", mKernelChunkNeumannAttn0,
                                 mOpenCLBackend->getCLTuneLevel(), "linear_attention_buf")
                    .first;
        }
        {
            // C2: chunk_build_neumann_attn
            mKernelChunkNeumannAttn1 = runtime->buildKernel("linear_attention_buf", "chunk_build_neumann_attn_step1",
                                                            chunkOpts, mOpenCLBackend->getPrecision());
            OPENCL_CHECK_KERNEL(mKernelChunkNeumannAttn1);
            mGWSChunkNeumannAttn1 = {(uint32_t)chunkSize, (uint32_t)(H * numChunks), (uint32_t)batch};
            mLWSChunkNeumannAttn1 = {(uint32_t)chunkSize, 1, 1};
            uint32_t idx = 0;
            cl_int ret = CL_SUCCESS;
            ret |= mKernelChunkNeumannAttn1->get().setArg(idx++, openCLBuffer(mAttnMatrixBuf.get()));
            ret |= mKernelChunkNeumannAttn1->get().setArg(idx++, batch);
            ret |= mKernelChunkNeumannAttn1->get().setArg(idx++, convDim);
            ret |= mKernelChunkNeumannAttn1->get().setArg(idx++, seqLen);
            ret |= mKernelChunkNeumannAttn1->get().setArg(idx++, H);
            ret |= mKernelChunkNeumannAttn1->get().setArg(idx++, dk);
            ret |= mKernelChunkNeumannAttn1->get().setArg(idx++, key_dim);
            ret |= mKernelChunkNeumannAttn1->get().setArg(idx++, gqa_factor);
            ret |= mKernelChunkNeumannAttn1->get().setArg(idx++, numChunks);
            MNN_CHECK_CL_SUCCESS(ret, "setArg chunk_build_neumann_attn_step1");
        }
    }

    // C3: chunk_correct_v
    mKernelChunkCorrectV =
        runtime->buildKernel("linear_attention_buf", "chunk_correct_v", chunkOpts, mOpenCLBackend->getPrecision());
    OPENCL_CHECK_KERNEL(mKernelChunkCorrectV);
    mGWSChunkCorrectV = {(uint32_t)UP_DIV(dv, 4), (uint32_t)(chunkSize * numChunks), (uint32_t)(batch * H)};
    {
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernelChunkCorrectV->get().setArg(idx++, openCLBuffer(mAttnMatrixBuf.get()));
        ret |= mKernelChunkCorrectV->get().setArg(idx++, openCLBuffer(mConvOutPrefill.get()));
        ret |= mKernelChunkCorrectV->get().setArg(idx++, openCLBuffer(inputs[2])); // beta
        ret |= mKernelChunkCorrectV->get().setArg(idx++, openCLBuffer(mGCumsumBuf.get()));
        ret |= mKernelChunkCorrectV->get().setArg(idx++, openCLBuffer(mVCorrectedBuf.get()));
        ret |= mKernelChunkCorrectV->get().setArg(idx++, openCLBuffer(mKCumdecayBuf.get()));
        ret |= mKernelChunkCorrectV->get().setArg(idx++, mGWSChunkCorrectV[0]);
        ret |= mKernelChunkCorrectV->get().setArg(idx++, mGWSChunkCorrectV[1]);
        ret |= mKernelChunkCorrectV->get().setArg(idx++, mGWSChunkCorrectV[2]);
        ret |= mKernelChunkCorrectV->get().setArg(idx++, convDim);
        ret |= mKernelChunkCorrectV->get().setArg(idx++, seqLen);
        ret |= mKernelChunkCorrectV->get().setArg(idx++, H);
        ret |= mKernelChunkCorrectV->get().setArg(idx++, dk);
        ret |= mKernelChunkCorrectV->get().setArg(idx++, dv);
        ret |= mKernelChunkCorrectV->get().setArg(idx++, key_dim);
        ret |= mKernelChunkCorrectV->get().setArg(idx++, gqa_factor);
        ret |= mKernelChunkCorrectV->get().setArg(idx++, numChunks);
        if (mGateFold) {
            ret |= mKernelChunkCorrectV->get().setArg(idx++, *mGateCoefBuf);
            ret |= mKernelChunkCorrectV->get().setArg(idx++, *mGateBiasBuf);
        }
        MNN_CHECK_CL_SUCCESS(ret, "setArg chunk_correct_v");
        auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelChunkCorrectV));
        mLWSChunkCorrectV =
            localWS3DDefault(mGWSChunkCorrectV, maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(), "chunk_correct_v",
                             mKernelChunkCorrectV, mOpenCLBackend->getCLTuneLevel(), "linear_attention_buf")
                .first;
    }

    // C5: chunk_qk_attn (reuses attn_matrix buffer)
    mKernelChunkQKAttn =
        runtime->buildKernel("linear_attention_buf", "chunk_qk_attn", chunkOpts, mOpenCLBackend->getPrecision());
    OPENCL_CHECK_KERNEL(mKernelChunkQKAttn);
    mGWSChunkQKAttn = {(uint32_t)chunkSize, (uint32_t)(chunkSize * numChunks), (uint32_t)(batch * H)};
    {
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernelChunkQKAttn->get().setArg(idx++, openCLBuffer(mConvOutPrefill.get()));
        ret |= mKernelChunkQKAttn->get().setArg(idx++, openCLBuffer(mGCumsumBuf.get()));
        ret |= mKernelChunkQKAttn->get().setArg(idx++, openCLBuffer(mAttnMatrixBuf.get())); // overwrite
        ret |= mKernelChunkQKAttn->get().setArg(idx++, mGWSChunkQKAttn[0]);
        ret |= mKernelChunkQKAttn->get().setArg(idx++, mGWSChunkQKAttn[1]);
        ret |= mKernelChunkQKAttn->get().setArg(idx++, mGWSChunkQKAttn[2]);
        ret |= mKernelChunkQKAttn->get().setArg(idx++, convDim);
        ret |= mKernelChunkQKAttn->get().setArg(idx++, seqLen);
        ret |= mKernelChunkQKAttn->get().setArg(idx++, H);
        ret |= mKernelChunkQKAttn->get().setArg(idx++, dk);
        ret |= mKernelChunkQKAttn->get().setArg(idx++, key_dim);
        ret |= mKernelChunkQKAttn->get().setArg(idx++, gqa_factor);
        ret |= mKernelChunkQKAttn->get().setArg(idx++, numChunks);
        ret |= mKernelChunkQKAttn->get().setArg(idx++, qScale);
        MNN_CHECK_CL_SUCCESS(ret, "setArg chunk_qk_attn");
        auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelChunkQKAttn));
        mLWSChunkQKAttn =
            localWS3DDefault(mGWSChunkQKAttn, maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(), "chunk_qk_attn",
                             mKernelChunkQKAttn, mOpenCLBackend->getCLTuneLevel(), "linear_attention_buf")
                .first;
    }

    // C6: chunk_compute_vnew (per-chunk, chunk_idx=11 set dynamically)
    mKernelChunkVnew =
        runtime->buildKernel("linear_attention_buf", "chunk_compute_vnew", chunkOpts, mOpenCLBackend->getPrecision());
    OPENCL_CHECK_KERNEL(mKernelChunkVnew);
    mGWSChunkVnew = {(uint32_t)UP_DIV(dv, 4), (uint32_t)chunkSize, (uint32_t)(batch * H)};
    {
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernelChunkVnew->get().setArg(idx++, openCLBuffer(mVCorrectedBuf.get()));
        ret |= mKernelChunkVnew->get().setArg(idx++, openCLBuffer(mKCumdecayBuf.get()));
        ret |= mKernelChunkVnew->get().setArg(
            idx++, openCLBuffer(mStateCache->mRecurrentStateTune.get())); // arg 2: state (tune first)
        ret |= mKernelChunkVnew->get().setArg(idx++, openCLBuffer(mVNewBuf.get()));
        ret |= mKernelChunkVnew->get().setArg(idx++, mGWSChunkVnew[0]);
        ret |= mKernelChunkVnew->get().setArg(idx++, mGWSChunkVnew[1]);
        ret |= mKernelChunkVnew->get().setArg(idx++, mGWSChunkVnew[2]);
        ret |= mKernelChunkVnew->get().setArg(idx++, dk);
        ret |= mKernelChunkVnew->get().setArg(idx++, dv);
        ret |= mKernelChunkVnew->get().setArg(idx++, H);
        ret |= mKernelChunkVnew->get().setArg(idx++, numChunks);
        ret |= mKernelChunkVnew->get().setArg(idx++, 0); // chunk_idx placeholder
        MNN_CHECK_CL_SUCCESS(ret, "setArg chunk_compute_vnew");
        auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelChunkVnew));
        mLWSChunkVnew =
            localWS3DDefault(mGWSChunkVnew, maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(), "chunk_compute_vnew",
                             mKernelChunkVnew, mOpenCLBackend->getCLTuneLevel(), "linear_attention_buf")
                .first;
        // Swap to real state buffer after tuning
        ret |= mKernelChunkVnew->get().setArg(2, openCLBuffer(mStateCache->mRecurrentState.get()));
    }

    // C6.5: chunk_output (per-chunk, chunk_idx=17 set dynamically)
    mKernelChunkOutput =
        runtime->buildKernel("linear_attention_buf", "chunk_output", chunkOpts, mOpenCLBackend->getPrecision());
    OPENCL_CHECK_KERNEL(mKernelChunkOutput);
    mGWSChunkOutput = {(uint32_t)UP_DIV(dv, 4) * chunkSize, (uint32_t)H, (uint32_t)batch};
    {
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernelChunkOutput->get().setArg(idx++, openCLBuffer(mConvOutPrefill.get()));
        ret |= mKernelChunkOutput->get().setArg(idx++, openCLBuffer(mAttnMatrixBuf.get())); // qk_attn after C5
        ret |= mKernelChunkOutput->get().setArg(idx++, openCLBuffer(mVNewBuf.get()));
        ret |= mKernelChunkOutput->get().setArg(idx++, openCLBuffer(mGCumsumBuf.get()));
        ret |= mKernelChunkOutput->get().setArg(
            idx++, openCLBuffer(mStateCache->mRecurrentState.get())); // arg 4: state (tune first)
        ret |= mKernelChunkOutput->get().setArg(idx++, openCLBuffer(outputs[0]));
        ret |= mKernelChunkOutput->get().setArg(idx++, mGWSChunkOutput[0]);
        ret |= mKernelChunkOutput->get().setArg(idx++, mGWSChunkOutput[1]);
        ret |= mKernelChunkOutput->get().setArg(idx++, mGWSChunkOutput[2]);
        ret |= mKernelChunkOutput->get().setArg(idx++, convDim);
        ret |= mKernelChunkOutput->get().setArg(idx++, seqLen);
        ret |= mKernelChunkOutput->get().setArg(idx++, H);
        ret |= mKernelChunkOutput->get().setArg(idx++, dk);
        ret |= mKernelChunkOutput->get().setArg(idx++, dv);
        ret |= mKernelChunkOutput->get().setArg(idx++, key_dim);
        ret |= mKernelChunkOutput->get().setArg(idx++, gqa_factor);
        ret |= mKernelChunkOutput->get().setArg(idx++, numChunks);
        ret |= mKernelChunkOutput->get().setArg(idx++, 0); // chunk_idx placeholder
        ret |= mKernelChunkOutput->get().setArg(idx++, qScale);
        MNN_CHECK_CL_SUCCESS(ret, "setArg chunk_output");
        auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelChunkOutput));
        mLWSChunkOutput =
            localWS3DDefault(mGWSChunkOutput, maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(), "chunk_output",
                             mKernelChunkOutput, mOpenCLBackend->getCLTuneLevel(), "linear_attention_buf")
                .first;
    }

    // C7: chunk_output_state_update (per-chunk, chunk_idx=17 set dynamically)
    mKernelChunkOutputUpdate = runtime->buildKernel("linear_attention_buf", "chunk_output_state_update", chunkOpts,
                                                    mOpenCLBackend->getPrecision());
    OPENCL_CHECK_KERNEL(mKernelChunkOutputUpdate);
    mGWSChunkOutputUpdate = {(uint32_t)UP_DIV(dv, 4) * dk, (uint32_t)H, (uint32_t)batch};
    {
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, openCLBuffer(mConvOutPrefill.get()));
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, openCLBuffer(mAttnMatrixBuf.get())); // qk_attn after C5
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, openCLBuffer(mVNewBuf.get()));
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, openCLBuffer(mGCumsumBuf.get()));
        ret |= mKernelChunkOutputUpdate->get().setArg(
            idx++, openCLBuffer(mStateCache->mRecurrentStateTune.get())); // arg 4: state (tune first)
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, openCLBuffer(outputs[0]));
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, mGWSChunkOutputUpdate[0]);
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, mGWSChunkOutputUpdate[1]);
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, mGWSChunkOutputUpdate[2]);
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, convDim);
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, seqLen);
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, H);
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, dk);
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, dv);
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, key_dim);
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, gqa_factor);
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, numChunks);
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, 0); // chunk_idx placeholder
        ret |= mKernelChunkOutputUpdate->get().setArg(idx++, qScale);
        MNN_CHECK_CL_SUCCESS(ret, "setArg chunk_output_state_update");
        auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelChunkOutputUpdate));
        mLWSChunkOutputUpdate =
            localWS3DDefault(mGWSChunkOutputUpdate, maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(),
                             "chunk_output_state_update", mKernelChunkOutputUpdate, mOpenCLBackend->getCLTuneLevel(),
                             "linear_attention_buf")
                .first;
        // Swap to real state buffer after tuning
        ret |= mKernelChunkOutputUpdate->get().setArg(4, openCLBuffer(mStateCache->mRecurrentState.get()));
    }

    // Round up chunked GWS
    for (auto& gws_lws : std::vector<std::pair<std::vector<uint32_t>*, std::vector<uint32_t>*>>{
             {&mGWSChunkCorrectV, &mLWSChunkCorrectV},
             {&mGWSChunkNeumannAttn0, &mLWSChunkNeumannAttn0},
             {&mGWSChunkNeumannAttn1, &mLWSChunkNeumannAttn1},
             {&mGWSChunkQKAttn, &mLWSChunkQKAttn},
             {&mGWSChunkVnew, &mLWSChunkVnew},
             {&mGWSChunkOutput, &mLWSChunkOutput},
             {&mGWSChunkOutputUpdate, &mLWSChunkOutputUpdate}}) {
        for (int d = 0; d < 3; ++d) {
            (*gws_lws.first)[d] = ROUND_UP((*gws_lws.first)[d], std::max((uint32_t)1, (*gws_lws.second)[d]));
        }
    }

    return NO_ERROR;
}

ErrorCode LinearAttentionBufExecution::onExecuteChunkedPrefill(const std::vector<Tensor*>& inputs,
                                                               const std::vector<Tensor*>& outputs) {
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    int convStateSize = inputs[3]->length(2) - 1;

#ifdef ENABLE_OPENCL_TIME_PROFILER
    {
        cl::Event event;
        run3DKernelDefault(mKernelConvSiluPrefill, mGWSConvSiluPrefill, mLWSConvSiluPrefill, runtime, &event);
        runtime->pushEvent({"linear_attn_conv_silu", event});
    }
    if (convStateSize > 0) {
        cl::Event event;
        run3DKernelDefault(mKernelConvStateUpdatePrefill, mGWSConvStateUpdatePrefill, mLWSConvStateUpdatePrefill,
                           runtime, &event);
        runtime->pushEvent({"linear_attn_conv_state_update", event});
    }
    if (mUseQKL2Norm) {
        cl::Event event;
        run3DKernelDefault(mKernell2NormPrefill, mGWSl2NormPrefill, mLWSl2NormPrefill, runtime, &event);
        runtime->pushEvent({"l2_norm", event});
    }
    {
        cl::Event e;
        run3DKernelDefault(mKernelChunkGCumsum, mGWSChunkGCumsum, mLWSChunkGCumsum, runtime, &e);
        runtime->pushEvent({"chunk_g_cumsum", e});
    }
    {
        cl::Event e;
        run3DKernelDefault(mKernelChunkNeumannAttn0, mGWSChunkNeumannAttn0, mLWSChunkNeumannAttn0, runtime, &e);
        runtime->pushEvent({"chunk_build_neumann_attn0", e});
    }
    {
        cl::Event e;
        run3DKernelDefault(mKernelChunkNeumannAttn1, mGWSChunkNeumannAttn1, mLWSChunkNeumannAttn1, runtime, &e);
        runtime->pushEvent({"chunk_build_neumann_attn1", e});
    }
    {
        cl::Event e;
        run3DKernelDefault(mKernelChunkCorrectV, mGWSChunkCorrectV, mLWSChunkCorrectV, runtime, &e);
        runtime->pushEvent({"chunk_correct_v", e});
    }
    {
        cl::Event e;
        run3DKernelDefault(mKernelChunkQKAttn, mGWSChunkQKAttn, mLWSChunkQKAttn, runtime, &e);
        runtime->pushEvent({"chunk_qk_attn", e});
    }
    for (int c = 0; c < mNumChunks; ++c) {
        mKernelChunkVnew->get().setArg(11, c);
        mKernelChunkOutput->get().setArg(17, c);
        mKernelChunkOutputUpdate->get().setArg(17, c);
        {
            cl::Event e;
            run3DKernelDefault(mKernelChunkVnew, mGWSChunkVnew, mLWSChunkVnew, runtime, &e);
            runtime->pushEvent({"chunk_vnew_" + std::to_string(c), e});
        }
        {
            cl::Event e;
            runKernel2D(mKernelChunkOutput, mGWSChunkOutput, mLWSChunkOutput, runtime, &e);
            runtime->pushEvent({"chunk_output_" + std::to_string(c), e});
        }
        {
            cl::Event e;
            run3DKernelDefault(mKernelChunkOutputUpdate, mGWSChunkOutputUpdate, mLWSChunkOutputUpdate, runtime, &e);
            runtime->pushEvent({"chunk_update" + std::to_string(c), e});
        }
    }
#else
    // Common kernels
    run3DKernelDefault(mKernelConvSiluPrefill, mGWSConvSiluPrefill, mLWSConvSiluPrefill, runtime);
    if (convStateSize > 0) {
        run3DKernelDefault(mKernelConvStateUpdatePrefill, mGWSConvStateUpdatePrefill, mLWSConvStateUpdatePrefill,
                           runtime);
    }
    if (mUseQKL2Norm) {
        run3DKernelDefault(mKernell2NormPrefill, mGWSl2NormPrefill, mLWSl2NormPrefill, runtime);
    }
    // Chunked prefill: C1 → C2 → C3, C4 → C5 → loop(C6, C7)
    run3DKernelDefault(mKernelChunkGCumsum, mGWSChunkGCumsum, mLWSChunkGCumsum, runtime);
    run3DKernelDefault(mKernelChunkNeumannAttn0, mGWSChunkNeumannAttn0, mLWSChunkNeumannAttn0, runtime);
    run3DKernelDefault(mKernelChunkNeumannAttn1, mGWSChunkNeumannAttn1, mLWSChunkNeumannAttn1, runtime);
    run3DKernelDefault(mKernelChunkCorrectV, mGWSChunkCorrectV, mLWSChunkCorrectV, runtime);
    run3DKernelDefault(mKernelChunkQKAttn, mGWSChunkQKAttn, mLWSChunkQKAttn, runtime);
    for (int c = 0; c < mNumChunks; ++c) {
        mKernelChunkVnew->get().setArg(11, c);         // chunk_idx at position 11
        mKernelChunkOutput->get().setArg(17, c);       // chunk_idx at position 17
        mKernelChunkOutputUpdate->get().setArg(17, c); // chunk_idx at position 17
        run3DKernelDefault(mKernelChunkVnew, mGWSChunkVnew, mLWSChunkVnew, runtime);
        runKernel2D(mKernelChunkOutput, mGWSChunkOutput, mLWSChunkOutput, runtime);
        run3DKernelDefault(mKernelChunkOutputUpdate, mGWSChunkOutputUpdate, mLWSChunkOutputUpdate, runtime);
    }
#endif

    return NO_ERROR;
}

ErrorCode LinearAttentionBufExecution::onExecute(const std::vector<Tensor*>& inputs,
                                                 const std::vector<Tensor*>& outputs) {
    const bool loadingFromDisk =
        mMeta != nullptr && mMeta->file_flag == KVMeta::PendingRead && mMeta->file_name.size() > 0;
    // The recurrent state folds every past token, so it can only continue, reset, or be restored from disk.
    if (mMeta != nullptr && mMeta->remove > 0 && (mMeta->previous != mMeta->remove || mMeta->n_reserve > 0) &&
        !loadingFromDisk) {
        MNN_ERROR("OpenCL LinearAttention: cannot erase part of the %zu-token history; reset all of it instead\n",
                  mMeta->previous);
        return NOT_SUPPORT;
    }
    // onResize() may be skipped when shapes are unchanged. Ensure state is reset here too.
    if (mMeta != nullptr && mMeta->previous == mMeta->remove) {
        if (!loadingFromDisk) {
            auto runtime = mOpenCLBackend->getOpenCLRuntime();
            int bytesPerElement = mOpenCLBackend->fpBytes();
            if (mStateCache->mConvState.get() != nullptr) {
                cl_int res;
                int bufferBytes = mStateCache->mConvState->elementSize() * bytesPerElement;
                void* mapPtr =
                    runtime->commandQueue().enqueueMapBuffer(openCLBuffer(mStateCache->mConvState.get()), true,
                                                             CL_MAP_WRITE, 0, bufferBytes, nullptr, nullptr, &res);
                if (mapPtr != nullptr && res == CL_SUCCESS) {
                    ::memset(mapPtr, 0, bufferBytes);
                    runtime->commandQueue().enqueueUnmapMemObject(openCLBuffer(mStateCache->mConvState.get()), mapPtr);
                }
            }
            if (mStateCache->mRecurrentState.get() != nullptr) {
                cl_int res;
                int bufferBytes = mStateCache->mRecurrentState->elementSize() * bytesPerElement;
                void* mapPtr =
                    runtime->commandQueue().enqueueMapBuffer(openCLBuffer(mStateCache->mRecurrentState.get()), true,
                                                             CL_MAP_WRITE, 0, bufferBytes, nullptr, nullptr, &res);
                if (mapPtr != nullptr && res == CL_SUCCESS) {
                    ::memset(mapPtr, 0, bufferBytes);
                    runtime->commandQueue().enqueueUnmapMemObject(openCLBuffer(mStateCache->mRecurrentState.get()),
                                                                  mapPtr);
                }
            }
        }
    }

    // Capture layer_index once per prefix-cache session (chunk 1, marked by
    // previous == remove); chunks 2..N reuse it. Mirrors CPULinearAttention /
    // CPUKVCacheManager once-per-session advancement so hybrid models keep the
    // shared counter consistent and don't clobber other layers' prefix files.
    if (mMeta != nullptr && mMeta->file_name.size() > 0 &&
        (mMeta->file_flag == KVMeta::PendingWrite || mMeta->file_flag == KVMeta::PendingRead) &&
        mMeta->previous == mMeta->remove) {
        mStateCache->mPrefixLayerIndex = mMeta->layer_index;
        mMeta->layer_index = (mMeta->layer_index + 1) % mMeta->layer_nums;
    }

    loadPrefixState();
    ErrorCode code = mUseChunkedPrefill ? onExecuteChunkedPrefill(inputs, outputs) : onExecuteBody(inputs, outputs);
    savePrefixState();
    return code;
}

static bool _laMapCopy(OpenCLRuntime* runtime, Tensor* t, size_t bytes, void* host, bool toDevice) {
    cl_int res;
    void* p = runtime->commandQueue().enqueueMapBuffer(openCLBuffer(t), true, toDevice ? CL_MAP_WRITE : CL_MAP_READ, 0,
                                                       bytes, nullptr, nullptr, &res);
    if (p == nullptr || res != CL_SUCCESS) {
        return false;
    }
    if (toDevice) {
        ::memcpy(p, host, bytes);
    } else {
        ::memcpy(host, p, bytes);
    }
    runtime->commandQueue().enqueueUnmapMemObject(openCLBuffer(t), p);
    return true;
}

// Restore conv (.k) and recurrent (.v) state from the prefix cache, as CPULinearAttention does.
void LinearAttentionBufExecution::loadPrefixState() {
    if (mMeta == nullptr || mMeta->file_name.empty() || mMeta->file_flag != KVMeta::PendingRead ||
        mStateCache->mPrefixLayerIndex < 0 || mPrefixCacheDir.empty()) {
        return;
    }
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    const int fp = mOpenCLBackend->fpBytes();
    std::string base =
        MNNFilePathConcat(mPrefixCacheDir, mMeta->file_name) + "_" + std::to_string(mStateCache->mPrefixLayerIndex);
    Tensor* states[2] = {mStateCache->mConvState.get(), mStateCache->mRecurrentState.get()};
    const char* suffix[2] = {".k", ".v"};
    for (int i = 0; i < 2; ++i) {
        if (states[i] == nullptr) {
            continue;
        }
        std::string path = base + suffix[i];
        size_t bytes = (size_t)states[i]->elementSize() * fp;
        auto fd = MNNOpenFile(path.c_str(), MNN_FILE_READ);
        if (fd == INVALID_FILE) {
            MNN_PRINT("OpenCL LinearAttention: failed to open prefix cache file %s\n", path.c_str());
            continue;
        }
        size_t size = MNNGetFileSize(fd);
        if (size == bytes) {
            void* map = MNNMmapFile(fd, size, true);
            if (map != nullptr) {
                _laMapCopy(runtime, states[i], bytes, map, true);
                MNNUnmapFile(map, size);
            }
        } else {
            MNN_PRINT("OpenCL LinearAttention: prefix cache %s has %zu bytes, expected %zu\n", path.c_str(), size,
                      bytes);
        }
        MNNCloseFile(fd);
    }
}

// Dump the state after every prefill chunk while writing the prefix cache (cumulative, as on CPU).
void LinearAttentionBufExecution::savePrefixState() {
    if (mMeta == nullptr || mMeta->file_name.empty() || mMeta->file_flag != KVMeta::PendingWrite ||
        mStateCache->mPrefixLayerIndex < 0 || mPrefixCacheDir.empty()) {
        return;
    }
    if (mOpenCLBackend->isUseRecordQueue()) {
        MNN_ERROR("OpenCL LinearAttention: prefix cache write skipped with record queue\n");
        return;
    }
    MNNCreateDir(mPrefixCacheDir.c_str());
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    const int fp = mOpenCLBackend->fpBytes();
    std::string base =
        MNNFilePathConcat(mPrefixCacheDir, mMeta->file_name) + "_" + std::to_string(mStateCache->mPrefixLayerIndex);
    Tensor* states[2] = {mStateCache->mConvState.get(), mStateCache->mRecurrentState.get()};
    const char* suffix[2] = {".k", ".v"};
    for (int i = 0; i < 2; ++i) {
        if (states[i] == nullptr) {
            continue;
        }
        std::string path = base + suffix[i];
        size_t bytes = (size_t)states[i]->elementSize() * fp;
        auto fd = MNNCreateFile(path.c_str());
        if (fd == INVALID_FILE) {
            MNN_PRINT("OpenCL LinearAttention: failed to create prefix cache file %s\n", path.c_str());
            continue;
        }
        MNNSetFileSize(fd, bytes);
        void* map = MNNMmapFile(fd, bytes);
        if (map != nullptr) {
            _laMapCopy(runtime, states[i], bytes, map, false);
            MNNUnmapFile(map, bytes);
        }
        MNNCloseFile(fd);
    }
}

ErrorCode LinearAttentionBufExecution::onExecuteBody(const std::vector<Tensor*>& inputs,
                                                     const std::vector<Tensor*>& outputs) {
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    int convStateSize = inputs[linearAttentionWeightIndex(mAttentionType == "short_conv", inputs.size())]->length(2) - 1;

    if (mAttentionType == "short_conv") {
#ifdef ENABLE_OPENCL_TIME_PROFILER
        {
            cl::Event event;
            run3DKernelDefault(mKernelShortConv, mGWSShortConv, mLWSShortConv, runtime, &event);
            runtime->pushEvent({"linear_attn_short_conv_nosilu", event});
        }
        if (convStateSize > 0) {
            cl::Event event;
            run3DKernelDefault(mKernelShortConvStateUpdate, mGWSShortConvStateUpdate, mLWSShortConvStateUpdate, runtime,
                               &event);
            runtime->pushEvent({"linear_attn_short_conv_state_update", event});
        }
        {
            cl::Event event;
            run3DKernelDefault(mKernelShortConvOutput, mGWSShortConvOutput, mLWSShortConvOutput, runtime, &event);
            runtime->pushEvent({"linear_attn_short_conv_output", event});
        }
#else
        if (mOpenCLBackend->isUseRecordQueue()) {
            mOpenCLBackend->addRecord(mRecording, mOpRecordUpdateInfo);
            return NO_ERROR;
        }
        run3DKernelDefault(mKernelShortConv, mGWSShortConv, mLWSShortConv, runtime);
        if (convStateSize > 0) {
            run3DKernelDefault(mKernelShortConvStateUpdate, mGWSShortConvStateUpdate, mLWSShortConvStateUpdate,
                               runtime);
        }
        run3DKernelDefault(mKernelShortConvOutput, mGWSShortConvOutput, mLWSShortConvOutput, runtime);
#endif
        return NO_ERROR;
    }

#ifdef ENABLE_OPENCL_TIME_PROFILER
    {
        cl::Event event;
        run3DKernelDefault(mKernelConvSilu, mGWSConvSilu, mLWSConvSilu, runtime, &event);
        runtime->pushEvent({"linear_attn_conv_silu", event});
    }
    if (convStateSize > 0) {
        cl::Event event;
        run3DKernelDefault(mKernelConvStateUpdate, mGWSConvStateUpdate, mLWSConvStateUpdate, runtime, &event);
        runtime->pushEvent({"linear_attn_conv_state_update", event});
    }
    if (mUseQKL2Norm) {
        cl::Event event;
        run3DKernelDefault(mKernell2Norm, mGWSl2Norm, mLWSl2Norm, runtime, &event);
        runtime->pushEvent({"l2_norm", event});
    }
    {
        cl::Event event;
        runKernel2D(mKernelGatedDeltaRule, mGWSGatedDeltaRule, mLWSGatedDeltaRule, runtime, &event);
        runtime->pushEvent({"linear_attn_gated_delta_rule", event});
    }
#else
    if (mOpenCLBackend->isUseRecordQueue()) {
        mOpenCLBackend->addRecord(mRecording, mOpRecordUpdateInfo);
        return NO_ERROR;
    }
    run3DKernelDefault(mKernelConvSilu, mGWSConvSilu, mLWSConvSilu, runtime);
    if (convStateSize > 0) {
        run3DKernelDefault(mKernelConvStateUpdate, mGWSConvStateUpdate, mLWSConvStateUpdate, runtime);
    }
    if (mUseQKL2Norm) {
        run3DKernelDefault(mKernell2Norm, mGWSl2Norm, mLWSl2Norm, runtime);
    }
    runKernel2D(mKernelGatedDeltaRule, mGWSGatedDeltaRule, mLWSGatedDeltaRule, runtime);
#endif

    return NO_ERROR;
}

bool LinearAttentionBufExecution::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (nullptr == dst) {
        return true;
    }
    auto exe = new LinearAttentionBufExecution(op, bn);
    // Share persistent state buffers between prefill and decode Executions
    exe->mStateCache = mStateCache;
    *dst = exe;
    return true;
}

class LinearAttentionBufCreator : public OpenCLBackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        auto param = op->main_as_LinearAttentionParam();
        if (param != nullptr && param->attn_type() != nullptr && param->attn_type()->str() == "gated_delta_rule" &&
            param->head_v_dim() % 4 != 0) {
            // The current gated-delta kernels update recurrent state with float4 vectors.
            return nullptr;
        }
        for (int i = 0; i < inputs.size(); ++i) {
            TensorUtils::setTensorSupportPack(inputs[i], false);
        }
        for (int i = 0; i < outputs.size(); ++i) {
            TensorUtils::setTensorSupportPack(outputs[i], false);
        }
        OPENCL_CREATOR_CHECK(new LinearAttentionBufExecution(op, backend));
    }
};
REGISTER_OPENCL_OP_CREATOR_TRANSFORMER(LinearAttentionBufCreator, OpType_LinearAttention, BUFFER);

} // namespace OpenCL
} // namespace MNN
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
