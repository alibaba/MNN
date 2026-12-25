//
//  MetalLinearAttention.mm
//  MNN
//
//  Created by MNN on 2026/02/12.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#import "MetalLinearAttention.hpp"
#import "MNNMetalContext.h"
#import "MetalLinearAttentionShader.hpp"
#import "MetalEnv.hpp"
#import "core/TensorUtils.hpp"
#include "core/StatePolicies.hpp"
#include "core/AttentionCommon.hpp"
#include "core/AttentionState.hpp"
#import "core/MNNFileUtils.h"
#include <cstddef>
#include <cstdio>
#include <cstdlib>

#if MNN_METAL_ENABLED
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

namespace MNN {

// short_conv uses [qkv, conv_weight]; preserve legacy slots and acceptance of trailing inputs.
// Must match LinearAttnParam in MetalLinearAttentionShader.hpp
struct LinearAttnParam {
    int batch;
    int conv_dim;
    int seq_len;
    int kernel_size;
    int conv_state_size;
    int num_k_heads;
    int num_v_heads;
    int head_k_dim;
    int head_v_dim;
    int key_dim;
    int val_dim;
    int gqa_factor;
    int use_l2norm;
    int qkv_c4;
    int gate_c4;
    int beta_c4;
    int output_c4;
    float q_scale;
    int commit_len;    // speculative rollback: pending tokens to replay before this block
    int pending_seq;   // length of the saved pending block
    int lazy_mode;     // 1: do not persist state after the new block (spec verify)
    // gate/beta chain fold (gate_c4 & 2 / beta_c4 & 2): per-head constants
    // -exp(A_log)[h] and dt_bias[h]; capped at kMaxFoldHeads heads.
    float gate_coef[64];
    float gate_bias[64];
};
// Capacity of the fold constant arrays above; a model with more v-heads cannot
// use the fold (checked at create time).
static constexpr int kMaxFoldHeads = (int)(sizeof(LinearAttnParam::gate_coef) / sizeof(float));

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

// Acquire the whole replacement before touching the current slot. Tensor ownership
// returns only successfully acquired STATIC allocations on failure.
static ErrorCode growPendingBlock(Backend* backend, MetalStateCache::PendingBlock& slot,
                                  int batch, int convDim, int seqLen, int heads, int dk, int dv) {
    if (slot.capacity >= seqLen) {
        return NO_ERROR;
    }
    MetalStateCache::PendingBlock next;
    auto acquire = [backend](std::shared_ptr<Tensor>& tensor, const std::vector<int>& dims) {
        std::shared_ptr<Tensor> candidate(Tensor::createDevice<float>(dims));
        if (!backend->onAcquireBuffer(candidate.get(), Backend::STATIC)) {
            return false;
        }
        tensor = std::move(candidate);
        return true;
    };
    if (!acquire(next.qkvRaw, {batch, convDim, seqLen}) ||
        !acquire(next.k, {batch, seqLen, heads, dk}) ||
        !acquire(next.v, {batch, seqLen, heads, dv}) ||
        !acquire(next.gate, {batch, seqLen, heads}) ||
        !acquire(next.beta, {batch, seqLen, heads})) {
        return OUT_OF_MEMORY;
    }
    next.capacity = seqLen;
    slot = std::move(next);
    return NO_ERROR;
}

// CPU address of a STATIC Metal state tensor (shared storage mode).
static inline uint8_t* metalStatePtr(const std::shared_ptr<Tensor>& t) {
    auto device = (id<MTLBuffer>)((MetalRuntimeAllocator::MetalBufferAlloc *)t->deviceId())->getBuffer();
    return (uint8_t*)device.contents + TensorUtils::getDescribeOrigin(t.get())->offset;
}

MetalLinearAttention::MetalLinearAttention(Backend *backend, const MNN::Op* op)
    : MetalExecution(backend) {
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
        // The folded graph no longer contains the gate chain, so neither of the
        // rejections below has a fallback: running unfolded would consume the
        // raw `a` projection as the decay gate.
        if (param->gate_coef() == nullptr || param->gate_bias() == nullptr ||
            (int)param->gate_coef()->size() != mNumVHeads || (int)param->gate_bias()->size() != mNumVHeads) {
            MNN_ERROR("MetalLinearAttention: gate_fold set but gate_coef/gate_bias missing or wrong size\n");
            mValid = false;
            return;
        }
        if (mNumVHeads > kMaxFoldHeads) {
            MNN_ERROR("MetalLinearAttention: gate_fold needs num_v_heads <= %d, got %d\n", kMaxFoldHeads, mNumVHeads);
            mValid = false;
            return;
        }
        mGateCoef.assign(param->gate_coef()->begin(), param->gate_coef()->end());
        mGateBias.assign(param->gate_bias()->begin(), param->gate_bias()->end());
    }

    auto mtbn = static_cast<MetalBackend *>(backend);
    mPrefixCacheDir = mtbn->getRuntime()->hint().prefixcacheDirPath;
    auto context = (__bridge MNNMetalContext *)mtbn->context();
    mParamBuffer = [context newDeviceBuffer:sizeof(LinearAttnParam) access:CPUWriteOnly];
    mParamBufferFlush = [context newDeviceBuffer:sizeof(LinearAttnParam) access:CPUWriteOnly];
    auto pipelineReady = [context](id<MTLComputePipelineState> pipeline, NSUInteger threads) {
        return pipeline != nil && pipeline.maxTotalThreadsPerThreadgroup >= threads &&
               pipeline.staticThreadgroupMemoryLength <= context.device.maxThreadgroupMemoryLength;
    };

    // Compile shader pipelines
    MTLCompileOptions *option = [[MTLCompileOptions alloc] init];
    auto rt = (MetalRuntime *)mtbn->runtime();
    bool useFp16 = mtbn->useFp16InsteadFp32();
    if (useFp16) {
        option.preprocessorMacros = @{@"MNN_METAL_FLOAT16_STORAGE" : @"1"};
    }

    if (mAttentionType == "short_conv") {
        std::vector<std::string> commonKeys;
        if (useFp16) {
            commonKeys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
        }
        auto buildShortPipeline = [&](const char* kernel) -> id<MTLComputePipelineState> {
            auto keys = commonKeys;
            keys.insert(keys.begin(), kernel);
            id<MTLComputePipelineState> pipeline = rt->findPipeline(keys);
            if (nil == pipeline) {
                pipeline = mtbn->makeComputePipelineWithSourceOption(gLinearAttnShortConv(), kernel, option);
                rt->insertPipeline(keys, pipeline);
            }
            return pipeline;
        };
        mShortConvPipeline = buildShortPipeline("linear_attn_short_conv_nosilu");
        mShortConvStateUpdatePipeline = buildShortPipeline("linear_attn_short_conv_state_update");
        mShortConvOutputPipeline = buildShortPipeline("linear_attn_short_conv_output");
        return;
    }

    // ── Conv + SiLU pipeline (used every forward) ──────────────────────
    {
        std::vector<std::string> keys = {"linear_attn_conv_silu"};
        if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
        mConvSiluPipeline = rt->findPipeline(keys);
        if (nil == mConvSiluPipeline) {
            mConvSiluPipeline = mtbn->makeComputePipelineWithSourceOption(gLinearAttnConvSilu(), "linear_attn_conv_silu", option);
            rt->insertPipeline(keys, mConvSiluPipeline);
        }
    }
    {
        std::vector<std::string> keys = {"linear_attn_conv_silu_row4"};
        if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
        mConvSiluRow4Pipeline = rt->findPipeline(keys);
        if (nil == mConvSiluRow4Pipeline) {
            mConvSiluRow4Pipeline = mtbn->makeComputePipelineWithSourceOption(
                gLinearAttnConvSilu(), "linear_attn_conv_silu_row4", option, true);
                if (!pipelineReady(mConvSiluRow4Pipeline, 1)) mConvSiluRow4Pipeline = nil;
            if (nil != mConvSiluRow4Pipeline) {
                rt->insertPipeline(keys, mConvSiluRow4Pipeline);
            }
        }
    }
    {
        std::vector<std::string> keys = {"linear_attn_conv_silu_state_decode"};
        if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
        mConvSiluStateDecodePipeline = rt->findPipeline(keys);
        if (nil == mConvSiluStateDecodePipeline) {
            mConvSiluStateDecodePipeline = mtbn->makeComputePipelineWithSourceOption(
                gLinearAttnConvSilu(), "linear_attn_conv_silu_state_decode", option, true);
                if (!pipelineReady(mConvSiluStateDecodePipeline, 1)) mConvSiluStateDecodePipeline = nil;
            if (nil != mConvSiluStateDecodePipeline) {
                rt->insertPipeline(keys, mConvSiluStateDecodePipeline);
            }
        }
    }
    {
        std::vector<std::string> keys = {"linear_attn_conv_state_update"};
        if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
        mConvStateUpdatePipeline = rt->findPipeline(keys);
        if (nil == mConvStateUpdatePipeline) {
            mConvStateUpdatePipeline = mtbn->makeComputePipelineWithSourceOption(gLinearAttnConvSilu(), "linear_attn_conv_state_update", option);
            rt->insertPipeline(keys, mConvStateUpdatePipeline);
        }
    }
    {
        std::vector<std::string> keys = {"linear_attn_conv_state_commit"};
        if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
        mConvCommitPipeline = rt->findPipeline(keys);
        if (nil == mConvCommitPipeline) {
            mConvCommitPipeline = mtbn->makeComputePipelineWithSourceOption(gLinearAttnConvSilu(), "linear_attn_conv_state_commit", option);
            rt->insertPipeline(keys, mConvCommitPipeline);
        }
    }
    {
        std::vector<std::string> keys = {"linear_attn_qkvraw_save"};
        if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
        mQKVRawSavePipeline = rt->findPipeline(keys);
        if (nil == mQKVRawSavePipeline) {
            mQKVRawSavePipeline = mtbn->makeComputePipelineWithSourceOption(gLinearAttnConvSilu(), "linear_attn_qkvraw_save", option);
            rt->insertPipeline(keys, mQKVRawSavePipeline);
        }
    }
    // ── QKV prep pipelines: scalar (baseline) and simdgroup (short prefill) ──
    {
        std::vector<std::string> keys = {"linear_attn_qkv_prep"};
        if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
        mQKVPrepPipeline = rt->findPipeline(keys);
        if (nil == mQKVPrepPipeline) {
            mQKVPrepPipeline = mtbn->makeComputePipelineWithSourceOption(gLinearAttnGatedDeltaRule(), "linear_attn_qkv_prep", option);
            rt->insertPipeline(keys, mQKVPrepPipeline);
        }
    }
    // Simdgroup-optimized QKV prep: used for short prefill (2 <= L < 16).
    // Uses compile-time head dims for register-resident buffers.
    if (rt->supportSimdGroupReduce()) {
        constexpr int kMaxHeadDim = 512;
        if (mHeadKDim > 0 && mHeadKDim <= kMaxHeadDim &&
            mHeadVDim > 0 && mHeadVDim <= kMaxHeadDim) {
            const int simdItersK = (mHeadKDim + 31) / 32;
            const int simdItersV = (mHeadVDim + 31) / 32;
            MTLCompileOptions *qkvOpt = [[MTLCompileOptions alloc] init];
            NSMutableDictionary *qkvMacros = [NSMutableDictionary dictionary];
            if (useFp16) qkvMacros[@"MNN_METAL_FLOAT16_STORAGE"] = @"1";
            qkvMacros[@"HEAD_K_DIM"]   = [NSString stringWithFormat:@"%d", mHeadKDim];
            qkvMacros[@"HEAD_V_DIM"]   = [NSString stringWithFormat:@"%d", mHeadVDim];
            qkvMacros[@"SIMD_ITERS_K"] = [NSString stringWithFormat:@"%d", simdItersK];
            qkvMacros[@"SIMD_ITERS_V"] = [NSString stringWithFormat:@"%d", simdItersV];
            qkvOpt.preprocessorMacros = qkvMacros;

            std::string qkvKey = "QKV_PREP_SG_dk" + std::to_string(mHeadKDim) +
                                 "_dv" + std::to_string(mHeadVDim);
            std::vector<std::string> keys = {"linear_attn_qkv_prep_sg", qkvKey};
            if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
            mQKVPrepSGPipeline = rt->findPipeline(keys);
            if (nil == mQKVPrepSGPipeline) {
                mQKVPrepSGPipeline = mtbn->makeComputePipelineWithSourceOption(
                    gLinearAttnQKVPrepSG(), "linear_attn_qkv_prep_sg", qkvOpt, true);
                if (!pipelineReady(mQKVPrepSGPipeline, 128)) mQKVPrepSGPipeline = nil;
                if (nil != mQKVPrepSGPipeline) rt->insertPipeline(keys, mQKVPrepSGPipeline);
            }
        }
    }

    // ── Simdgroup-based delta / decode pipelines ────────────────────────
    mUseSimdGroupOpt = rt->supportSimdGroupReduce();
    if (mUseSimdGroupOpt) {
        int simdIters = (mHeadKDim + 31) / 32;
        NSString *simdItersStr = [NSString stringWithFormat:@"%d", simdIters];
        MTLCompileOptions *sgOption = [[MTLCompileOptions alloc] init];
        NSMutableDictionary *sgMacros = [NSMutableDictionary dictionary];
        if (useFp16) sgMacros[@"MNN_METAL_FLOAT16_STORAGE"] = @"1";
        sgMacros[@"SIMD_ITERS"] = simdItersStr;
        sgOption.preprocessorMacros = sgMacros;

        std::string simdItersKey = "SIMD_ITERS_" + std::to_string(simdIters);
        // Simdgroup delta rule (used by short prefill unfused path)
        {
            std::vector<std::string> keys = {"linear_attn_gated_delta_rule_sg", simdItersKey};
            if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
            mGatedDeltaRuleSGPipeline = rt->findPipeline(keys);
            if (nil == mGatedDeltaRuleSGPipeline) {
                mGatedDeltaRuleSGPipeline = mtbn->makeComputePipelineWithSourceOption(
                    gLinearAttnGatedDeltaRuleSG(), "linear_attn_gated_delta_rule_sg", sgOption, true);
                if (!pipelineReady(mGatedDeltaRuleSGPipeline, 128)) mGatedDeltaRuleSGPipeline = nil;
                if (nil != mGatedDeltaRuleSGPipeline) rt->insertPipeline(keys, mGatedDeltaRuleSGPipeline);
            }
        }
        {
            std::vector<std::string> keys = {"linear_attn_verify_fused_sg", simdItersKey};
            if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
            mVerifyFusedSGPipeline = rt->findPipeline(keys);
            if (nil == mVerifyFusedSGPipeline) {
                mVerifyFusedSGPipeline = mtbn->makeComputePipelineWithSourceOption(
                    gLinearAttnGatedDeltaRuleSG(), "linear_attn_verify_fused_sg", sgOption, true);
                if (!pipelineReady(mVerifyFusedSGPipeline, 128)) mVerifyFusedSGPipeline = nil;
                if (nil != mVerifyFusedSGPipeline) rt->insertPipeline(keys, mVerifyFusedSGPipeline);
            }
        }
        // dk==128 vectorized variant (ftype4 lanes, register state)
        if (mHeadKDim == 128) {
            std::vector<std::string> keys = {"linear_attn_gated_delta_rule_sg_v4", simdItersKey};
            if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
            mGatedDeltaRuleSGV4Pipeline = rt->findPipeline(keys);
            if (nil == mGatedDeltaRuleSGV4Pipeline) {
                mGatedDeltaRuleSGV4Pipeline = mtbn->makeComputePipelineWithSourceOption(
                    gLinearAttnGatedDeltaRuleSG(), "linear_attn_gated_delta_rule_sg_v4", sgOption, true);
                if (!pipelineReady(mGatedDeltaRuleSGV4Pipeline, 128)) mGatedDeltaRuleSGV4Pipeline = nil;
                if (nil != mGatedDeltaRuleSGV4Pipeline) {
                    rt->insertPipeline(keys, mGatedDeltaRuleSGV4Pipeline);
                }
            }
        }
        // dk==64 vectorized variant (ftype2 lanes, register state)
        if (mHeadKDim == 64) {
            std::vector<std::string> keys = {"linear_attn_gated_delta_rule_sg_v2", simdItersKey};
            if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
            mGatedDeltaRuleSGV2Pipeline = rt->findPipeline(keys);
            if (nil == mGatedDeltaRuleSGV2Pipeline) {
                mGatedDeltaRuleSGV2Pipeline = mtbn->makeComputePipelineWithSourceOption(
                    gLinearAttnGatedDeltaRuleSG(), "linear_attn_gated_delta_rule_sg_v2", sgOption, true);
                if (!pipelineReady(mGatedDeltaRuleSGV2Pipeline, 128)) mGatedDeltaRuleSGV2Pipeline = nil;
                if (nil != mGatedDeltaRuleSGV2Pipeline) {
                    rt->insertPipeline(keys, mGatedDeltaRuleSGV2Pipeline);
                }
            }
        }
        // Master baseline fused decode kernel (fallback for fused_sg_align)
        {
            std::vector<std::string> keys = {"linear_attn_fused_sg", simdItersKey};
            if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
            mGatedDeltaRuleFusedSGPipeline = rt->findPipeline(keys);
            if (nil == mGatedDeltaRuleFusedSGPipeline) {
                mGatedDeltaRuleFusedSGPipeline = mtbn->makeComputePipelineWithSourceOption(
                    gLinearAttnFusedSG(), "linear_attn_fused_sg", sgOption, true);
                if (!pipelineReady(mGatedDeltaRuleFusedSGPipeline, 128)) mGatedDeltaRuleFusedSGPipeline = nil;
                if (nil != mGatedDeltaRuleFusedSGPipeline) rt->insertPipeline(keys, mGatedDeltaRuleFusedSGPipeline);
            }
            if (nil == mGatedDeltaRuleSGPipeline || nil == mGatedDeltaRuleFusedSGPipeline) {
                mUseSimdGroupOpt = false;
            }
        }
        // fused_sg_align: register-resident state + D_K_ALIGNED for decode.
        // Preferred over fused_sg for decode (L=1) when available; used as the
        // fallback when the TG-shared-QK variant below is unavailable.
        int dkAligned = (mHeadKDim % 32 == 0) ? 1 : 0;
        NSString *dkAlignedStr = [NSString stringWithFormat:@"%d", dkAligned];
        std::string dkAlignedKey = "D_K_ALIGNED_" + std::to_string(dkAligned);
        {
            MTLCompileOptions *alignOpt = [[MTLCompileOptions alloc] init];
            NSMutableDictionary *alignMacros = [NSMutableDictionary dictionary];
            if (useFp16) alignMacros[@"MNN_METAL_FLOAT16_STORAGE"] = @"1";
            mFusedSGAlignSimds = 8;
            alignMacros[@"SIMD_ITERS"]  = simdItersStr;
            alignMacros[@"D_K_ALIGNED"] = dkAlignedStr;
            alignMacros[@"ALIGN_SIMDS_PER_TG"] =
                [NSString stringWithFormat:@"%d", mFusedSGAlignSimds];
            alignOpt.preprocessorMacros = alignMacros;

            std::vector<std::string> keys = {"linear_attn_fused_sg_align", simdItersKey, dkAlignedKey,
                                              "ALIGN_SIMDS_PER_TG_" + std::to_string(mFusedSGAlignSimds)};
            if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
            mFusedSGAlignPipeline = rt->findPipeline(keys);
            if (nil == mFusedSGAlignPipeline) {
                mFusedSGAlignPipeline = mtbn->makeComputePipelineWithSourceOption(
                    gLinearAttnFusedSGAlign(), "linear_attn_fused_sg_align", alignOpt, true);
                if (!pipelineReady(mFusedSGAlignPipeline, mFusedSGAlignSimds * 32)) mFusedSGAlignPipeline = nil;
                if (nil != mFusedSGAlignPipeline) rt->insertPipeline(keys, mFusedSGAlignPipeline);
            }
        }
        // fused_sg_tg: TG-shared-QK on top of fused_sg_align.
        // Requires d_v % SIMDS_PER_TG (== 4) == 0 so that all 4 SGs of a TG
        // share the same (b, h). Preferred over fused_sg_align for decode.
        mFusedSGTGSimds = 4;
        if (mHeadKDim > 0 && (mHeadVDim % mFusedSGTGSimds == 0)) {
            MTLCompileOptions *tgOpt = [[MTLCompileOptions alloc] init];
            NSMutableDictionary *tgMacros = [NSMutableDictionary dictionary];
            if (useFp16) tgMacros[@"MNN_METAL_FLOAT16_STORAGE"] = @"1";
            tgMacros[@"SIMD_ITERS"]   = simdItersStr;
            tgMacros[@"D_K_ALIGNED"]  = dkAlignedStr;
            tgMacros[@"HEAD_K_DIM"]   = [NSString stringWithFormat:@"%d", mHeadKDim];
            tgMacros[@"SIMDS_PER_TG"] = [NSString stringWithFormat:@"%d", mFusedSGTGSimds];
            tgOpt.preprocessorMacros = tgMacros;

            std::string tgDkKey = "DK_" + std::to_string(mHeadKDim);
            std::vector<std::string> keys = {"linear_attn_fused_sg_tg", simdItersKey,
                                              dkAlignedKey, tgDkKey,
                                              "SIMDS_PER_TG_" + std::to_string(mFusedSGTGSimds)};
            if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
            mFusedSGTGPipeline = rt->findPipeline(keys);
            if (nil == mFusedSGTGPipeline) {
                mFusedSGTGPipeline = mtbn->makeComputePipelineWithSourceOption(
                    gLinearAttnFusedSGTG(), "linear_attn_fused_sg_tg", tgOpt, true);
                if (!pipelineReady(mFusedSGTGPipeline, mFusedSGTGSimds * 32)) mFusedSGTGPipeline = nil;
                if (nil != mFusedSGTGPipeline) rt->insertPipeline(keys, mFusedSGTGPipeline);
            }
        }
        // Tensor-op chunk-64 prefill. A/P reuse conv_out's V storage after V
        // is backed up into the output; needs >= 128 V channels for the pair.
        mUseFlashChunk = mtbn->isSupportTensorApi() && mHeadKDim > 0 && mHeadKDim <= 128 &&
                         mHeadKDim % 16 == 0 && mHeadVDim >= 128 &&
                         mHeadVDim % mFlashDvBlock == 0;
        if (mUseFlashChunk) {
            const int requiredThreads = mFlashSimdsPerTG * 32;
            MTLCompileOptions *flashOption = [[MTLCompileOptions alloc] init];
            NSMutableDictionary *flashMacros = [NSMutableDictionary dictionary];
            if (useFp16) flashMacros[@"MNN_METAL_FLOAT16_STORAGE"] = @"1";
            flashMacros[@"CK_DK"] = [NSString stringWithFormat:@"%d", mHeadKDim];
            flashMacros[@"CK_DV"] = [NSString stringWithFormat:@"%d", mHeadVDim];
            flashMacros[@"CK_CHUNK"] = @"64";
            flashMacros[@"CK_W"] = [NSString stringWithFormat:@"%d", mFlashDvBlock];
            const bool preGen17CoopLayout = rt->gpuInfo().gen >= 13 && rt->gpuInfo().gen < 17;
            if (preGen17CoopLayout) {
                flashMacros[@"MNN_METAL_COOP_PRE_G17"] = @"1";
            }
            flashOption.preprocessorMacros = flashMacros;

            std::string flashKey = "CHUNK64_INPLACE_" + std::to_string(mHeadKDim) + "_" +
                                   std::to_string(mHeadVDim) + "_DVB" +
                                   std::to_string(mFlashDvBlock);
            if (preGen17CoopLayout) {
                flashKey += "_MNN_METAL_COOP_PRE_G17";
            }
            {
                std::vector<std::string> keys = {"linear_attn_chunk64_prep_inplace", flashKey};
                if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
                mFlashChunkPrepPipeline = rt->findPipeline(keys);
                if (nil == mFlashChunkPrepPipeline) {
                    mFlashChunkPrepPipeline = mtbn->makeComputePipelineWithSourceOption(
                        gLinearAttnChunk64Inplace(), "linear_attn_chunk64_prep_inplace", flashOption, true);
                    if (!pipelineReady(mFlashChunkPrepPipeline, requiredThreads)) mFlashChunkPrepPipeline = nil;
                    if (nil != mFlashChunkPrepPipeline) {
                        rt->insertPipeline(keys, mFlashChunkPrepPipeline);
                    }
                }
            }
            {
                std::vector<std::string> keys = {"linear_attn_chunk64_recurrent_inplace", flashKey};
                if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
                mFlashChunkScanPipeline = rt->findPipeline(keys);
                if (nil == mFlashChunkScanPipeline) {
                    mFlashChunkScanPipeline = mtbn->makeComputePipelineWithSourceOption(
                        gLinearAttnChunk64Inplace(), "linear_attn_chunk64_recurrent_inplace", flashOption, true);
                    if (!pipelineReady(mFlashChunkScanPipeline, requiredThreads)) mFlashChunkScanPipeline = nil;
                    if (nil != mFlashChunkScanPipeline) {
                        rt->insertPipeline(keys, mFlashChunkScanPipeline);
                    }
                }
            }
            if (nil == mFlashChunkPrepPipeline || nil == mFlashChunkScanPipeline ||
                mFlashChunkPrepPipeline.maxTotalThreadsPerThreadgroup < requiredThreads ||
                mFlashChunkScanPipeline.maxTotalThreadsPerThreadgroup < requiredThreads ||
                mFlashChunkPrepPipeline.staticThreadgroupMemoryLength > context.device.maxThreadgroupMemoryLength ||
                mFlashChunkScanPipeline.staticThreadgroupMemoryLength > context.device.maxThreadgroupMemoryLength) {
                MNN_PRINT("Metal LinearAttention Tensor pipelines unavailable; selecting non-Tensor path.\n");
                mFlashChunkPrepPipeline = nil;
                mFlashChunkScanPipeline = nil;
                mUseFlashChunk = false;
            }
        }
        // simdgroup_matrix port of flash_chunk for non-tensor-API devices
        // (gated to head_k_dim == 128).
        mUseFlashChunkSGMM = !mUseFlashChunk && rt->supportSimdGroupMatrix() &&
                             mHeadKDim == 128 &&
                             mHeadVDim >= mSgmmDvBlock && mHeadVDim % mSgmmDvBlock == 0;
        if (mUseFlashChunkSGMM) {
            MTLCompileOptions *sgmmOption = [[MTLCompileOptions alloc] init];
            NSMutableDictionary *sgmmMacros = [NSMutableDictionary dictionary];
            if (useFp16) sgmmMacros[@"MNN_METAL_FLOAT16_STORAGE"] = @"1";
            sgmmMacros[@"CHUNK_BT"] = @"16";
            sgmmMacros[@"HEAD_K_DIM"] = [NSString stringWithFormat:@"%d", mHeadKDim];
            sgmmMacros[@"HEAD_V_DIM"] = [NSString stringWithFormat:@"%d", mHeadVDim];
            sgmmMacros[@"DV_BLOCK"] = [NSString stringWithFormat:@"%d", mSgmmDvBlock];
            sgmmMacros[@"SIMDS_PER_TG"] = [NSString stringWithFormat:@"%d", mSgmmSimdsPerTG];
            sgmmOption.preprocessorMacros = sgmmMacros;

            std::string sgmmKey = "SGMM_" + std::to_string(mHeadKDim) + "_" +
                                  std::to_string(mHeadVDim) + "_BT16_DVB" +
                                  std::to_string(mSgmmDvBlock) + "_SG" +
                                  std::to_string(mSgmmSimdsPerTG);
            std::vector<std::string> keys = {"linear_attn_flash_chunk_sgmm", sgmmKey};
            if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
            mFlashChunkSGMMPipeline = rt->findPipeline(keys);
            if (nil == mFlashChunkSGMMPipeline) {
                mFlashChunkSGMMPipeline = mtbn->makeComputePipelineWithSourceOption(
                    gLinearAttnFlashChunkSGMM(), "linear_attn_flash_chunk_sgmm", sgmmOption, true);
                if (!pipelineReady(mFlashChunkSGMMPipeline, mSgmmSimdsPerTG * 32)) mFlashChunkSGMMPipeline = nil;
                if (nil != mFlashChunkSGMMPipeline) {
                    rt->insertPipeline(keys, mFlashChunkSGMMPipeline);
                }
            }
            if (nil == mFlashChunkSGMMPipeline ||
                mFlashChunkSGMMPipeline.maxTotalThreadsPerThreadgroup < mSgmmSimdsPerTG * 32) {
                mFlashChunkSGMMPipeline = nil;
                mUseFlashChunkSGMM = false;
            }
        }
        // ── Fused chunked prefill fallback ────────────────────────────
        const int simdsPerTG = 4;
        mUseFusedChunkSG = (mHeadVDim % simdsPerTG == 0) && (mHeadVDim >= simdsPerTG);
        if (mUseFusedChunkSG) {
            const int chunkBT = (mHeadKDim >= 128) ? 16 : 32;
            MTLCompileOptions *chunkOption = [[MTLCompileOptions alloc] init];
            NSMutableDictionary *chunkMacros = [NSMutableDictionary dictionary];
            if (useFp16) chunkMacros[@"MNN_METAL_FLOAT16_STORAGE"] = @"1";
            chunkMacros[@"SIMD_ITERS"]   = simdItersStr;
            chunkMacros[@"CHUNK_BT"]     = [NSString stringWithFormat:@"%d", chunkBT];
            chunkMacros[@"HEAD_K_DIM"]   = [NSString stringWithFormat:@"%d", mHeadKDim];
            chunkMacros[@"HEAD_V_DIM"]   = [NSString stringWithFormat:@"%d", mHeadVDim];
            chunkMacros[@"SIMDS_PER_TG"] = [NSString stringWithFormat:@"%d", simdsPerTG];
            chunkOption.preprocessorMacros = chunkMacros;

            std::string chunkKey = "CHUNK_" + std::to_string(mHeadKDim) + "_" +
                                   std::to_string(mHeadVDim) + "_BT" + std::to_string(chunkBT);
            std::vector<std::string> keys = {"linear_attn_fused_chunk_sg", chunkKey};
            if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
            mFusedChunkSGPipeline = rt->findPipeline(keys);
            if (nil == mFusedChunkSGPipeline) {
                mFusedChunkSGPipeline = mtbn->makeComputePipelineWithSourceOption(
                    gLinearAttnFusedChunkSG(), "linear_attn_fused_chunk_sg", chunkOption, true);
                if (!pipelineReady(mFusedChunkSGPipeline, mChunkTGThreads)) mFusedChunkSGPipeline = nil;
                if (nil != mFusedChunkSGPipeline) rt->insertPipeline(keys, mFusedChunkSGPipeline);
            }
            if (nil == mFusedChunkSGPipeline) {
                mUseFusedChunkSG = false;
            } else {
                mChunkTGThreads = simdsPerTG * 32;
            }
        }
    }
    // Scalar delta rule fallback (when SG-reduce is unavailable)
    {
        std::vector<std::string> keys = {"linear_attn_gated_delta_rule"};
        if (useFp16) keys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
        mGatedDeltaRulePipeline = rt->findPipeline(keys);
        if (nil == mGatedDeltaRulePipeline) {
            mGatedDeltaRulePipeline = mtbn->makeComputePipelineWithSourceOption(gLinearAttnGatedDeltaRule(), "linear_attn_gated_delta_rule", option);
            rt->insertPipeline(keys, mGatedDeltaRulePipeline);
        }
    }
}

ErrorCode MetalLinearAttention::onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
    if (!mStateCache) {
        return NOT_SUPPORT;
    }
    if (!mValid) return NOT_SUPPORT;
    auto* sequence = SequenceStatePolicy::fromBackend(backend());
    const bool loadingFromDisk = sequence != nullptr && sequence->loadsPrefix();
    RecurrentStatePolicy::Step history;
    const auto historyCode = RecurrentStatePolicy::resolveStep(backend(), loadingFromDisk, history, mStateCache->mPendingLen);
    if (historyCode != NO_ERROR) {
        return historyCode;
    }
    auto mtbn = static_cast<MetalBackend*>(backend());
    auto context = (__bridge MNNMetalContext*)mtbn->context();
    auto ready = [context](id<MTLComputePipelineState> pipeline) {
        return pipeline != nil && pipeline.maxTotalThreadsPerThreadgroup > 0 &&
               pipeline.staticThreadgroupMemoryLength <= context.device.maxThreadgroupMemoryLength;
    };
    const bool shortConvReady = mAttentionType == "short_conv" && mShortConvPipeline != nil &&
                               ready(mShortConvPipeline) && ready(mShortConvStateUpdatePipeline) &&
                               ready(mShortConvOutputPipeline);
    const bool deltaReady = mAttentionType != "short_conv" && mConvSiluPipeline != nil &&
                            ready(mConvSiluPipeline) && ready(mConvStateUpdatePipeline) &&
                            ready(mQKVPrepPipeline) && ready(mGatedDeltaRulePipeline) &&
                            ready(mConvCommitPipeline) && ready(mQKVRawSavePipeline) &&
                            (!mUseSimdGroupOpt || (mGatedDeltaRuleSGPipeline != nil &&
                                                  ready(mGatedDeltaRuleSGPipeline) &&
                                                  ready(mGatedDeltaRuleFusedSGPipeline)));
    if (!shortConvReady && !deltaReady) {
        MNN_ERROR("Metal LinearAttention required pipeline unavailable; resize stopped.\n");
        return NOT_SUPPORT;
    }
    const int weightIndex = linearAttentionWeightIndex(mAttentionType == "short_conv", inputs.size());
    if (weightIndex < 0 || outputs.empty()) {
        return INVALID_VALUE;
    }
    auto qkv = inputs[0];
    int batch = 0, convDim = 0, seqLen = 0;
    linearAttentionDims(qkv, batch, convDim, seqLen);
    mLastSeqLen = seqLen;
    // Re-register the gate/beta chain fold for onResizeEnd matching; fold
    // results persist across per-token resizes until gate/beta tensors change.
    if (mAttentionType == "gated_delta_rule") {
        if (mGateFold) {
            // Export-time fold (inputs[1]=raw_a, inputs[2]=raw_b). Must defer
            // the STATIC re-home to onResizeEnd: the pipeline sweep would
            // otherwise release it when the consumer's useCount exhausts.
            if (mFoldReq.rawA != inputs[1] || mFoldReq.rawB != inputs[2]) {
                mFoldReq = MetalBackend::LinearAttnFoldRequest();
                mFoldReq.rawA = inputs[1];
                mFoldReq.rawB = inputs[2];
                mFoldReq.gateCoef = mGateCoef;
                mFoldReq.gateBias = mGateBias;
                mFoldReq.exportFold = true;
            }
            mFoldReq.numHeads = mNumVHeads;
            static_cast<MetalBackend*>(backend())->registerLinearAttnFold(&mFoldReq);
        } else {
            if (mFoldReq.gate != inputs[1] || mFoldReq.beta != inputs[2]) {
                mFoldReq = MetalBackend::LinearAttnFoldRequest();
                mFoldReq.gate = inputs[1];
                mFoldReq.beta = inputs[2];
            }
            mFoldReq.numHeads = mNumVHeads;
            static_cast<MetalBackend*>(backend())->registerLinearAttnFold(&mFoldReq);
        }
    }
    int K_conv = inputs[weightIndex]->length(2);
    int convStateSize = K_conv - 1;
    int H = mNumVHeads;
    int dk = mHeadKDim;
    int dv = mHeadVDim;
    int convChannels = mAttentionType == "short_conv" ? mHeadVDim : convDim;
    bool needRecurrentState = mAttentionType != "short_conv";

    // ─── Persistent state buffers (STATIC): allocate once, shared via onClone ───
    int bytesPerElement = mtbn->useFp16InsteadFp32() ? 2 : 4;
    const bool needConvStateInit = mStateCache->mConvState.get() == nullptr;
    const bool needRecurrentStateInit = needRecurrentState && mStateCache->mRecurrentState.get() == nullptr;
    if (needConvStateInit || needRecurrentStateInit) {
        // First time: allocate and zero-initialize
        if (needConvStateInit) {
            int convStateTotal = ALIMAX(batch * convChannels * convStateSize, 1);
            mStateCache->mConvState.reset(Tensor::createDevice<float>({convStateTotal}));
            bool success = backend()->onAcquireBuffer(mStateCache->mConvState.get(), Backend::STATIC);
            if (!success) return OUT_OF_MEMORY;
            auto convDevice = (id<MTLBuffer>)((MetalRuntimeAllocator::MetalBufferAlloc *)mStateCache->mConvState->deviceId())->getBuffer();
            auto convPtr = (uint8_t*)convDevice.contents + TensorUtils::getDescribeOrigin(mStateCache->mConvState.get())->offset;
            ::memset(convPtr, 0, convStateTotal * bytesPerElement);
        }

        if (needRecurrentStateInit) {
            mStateCache->mRecurrentState.reset(Tensor::createDevice<float>({batch, H, dk, dv}));
            bool success = backend()->onAcquireBuffer(mStateCache->mRecurrentState.get(), Backend::STATIC);
            if (!success) return OUT_OF_MEMORY;
            auto rnnDevice = (id<MTLBuffer>)((MetalRuntimeAllocator::MetalBufferAlloc *)mStateCache->mRecurrentState->deviceId())->getBuffer();
            auto rnnPtr = (uint8_t*)rnnDevice.contents + TensorUtils::getDescribeOrigin(mStateCache->mRecurrentState.get())->offset;
            ::memset(rnnPtr, 0, batch * H * dk * dv * bytesPerElement);
        }
    } else if (sequence == nullptr && seqLen > 1) {
        ::memset(metalStatePtr(mStateCache->mConvState), 0,
                 (size_t)mStateCache->mConvState->elementSize() * bytesPerElement);
        if (mStateCache->mRecurrentState != nullptr) {
            ::memset(metalStatePtr(mStateCache->mRecurrentState), 0,
                     (size_t)mStateCache->mRecurrentState->elementSize() * bytesPerElement);
        }
    }

    // Pipeline force-resizes every decode token. Keep mConvOut alive when the
    // shape is unchanged so encode-replay recordings never dangle.
    const bool convOutChanged = mConvOut.get() == nullptr ||
                                mConvOut->length(0) != batch ||
                                mConvOut->length(1) != convChannels ||
                                mConvOut->length(2) != seqLen;
    if (convOutChanged) {
        mConvOut.reset(Tensor::createDevice<float>({batch, convChannels, seqLen}));
        mResizeGeneration++;
    }
    bool success = backend()->onAcquireBuffer(mConvOut.get(), Backend::DYNAMIC);
    const bool gotConvOut = success;


    bool needChunkStats = mUseSimdGroupOpt && seqLen >= 64 && mUseFlashChunk;
    bool gotChunkStats = false;
    if (needChunkStats) {
        // Padded to whole chunks so prep writes, and the scan reads, all 64
        // slots of the tail chunk — the gate cumsum of the padded lanes is a
        // live value (it carries the chunk total), not a maskable zero.
        const int paddedSeq = ((seqLen + 63) / 64) * 64;
        const bool statsChanged = mChunkStats.get() == nullptr ||
                                  mChunkStats->length(0) != batch * H ||
                                  mChunkStats->length(2) != paddedSeq;
        if (statsChanged) {
            mChunkStats.reset(Tensor::createDevice<int32_t>({batch * H, 4, paddedSeq}));
            mResizeGeneration++;
        }
        gotChunkStats = success && backend()->onAcquireBuffer(mChunkStats.get(), Backend::DYNAMIC);
        success = gotChunkStats;
    }

    // Fused decode kernels loop over L internally and read conv_out directly,
    // so short prefill (2 <= L < 16) shares the decode path: skips qkv_prep
    // and the mQ/mK/mV round-trip. Longer prefill takes a chunked kernel.
    bool fusedDecode      = mUseSimdGroupOpt && seqLen < 16;
    // Must mirror the onEncode branches: they all require mUseSimdGroupOpt, so
    // a base-SG compile failure must not skip the mQ/mK/mV allocation here.
    bool fusedLongPrefill = mUseSimdGroupOpt &&
                            ((seqLen >= 64 && mUseFlashChunk) ||
                             (seqLen >= 16 && mUseFlashChunkSGMM) ||
                             (seqLen >= 32 && mUseFusedChunkSG));
    // Register-state scan prefill (qkv_prep + delta_rule_sg_v4/v2) replaces the
    // chunked kernels on non-tensor-API devices. Tensor-API devices keep the
    // chunk64 flash path (untested there).
    bool scanPrefill = mUseSimdGroupOpt && !mUseFlashChunk &&
                       (mGatedDeltaRuleSGV4Pipeline != nil ||
                        mGatedDeltaRuleSGV2Pipeline != nil) && seqLen >= 16;
    if (scanPrefill) {
        fusedLongPrefill = false;
    }
    // A spec tag can change without a resize. Size scratch for the ordinary route too.
    bool needQKV = mAttentionType != "short_conv" && !fusedDecode && !fusedLongPrefill;
    bool gotQ = false, gotK = false, gotV = false;
    if (needQKV) {
        // Same reasoning as mConvOut above: keep the Tensor objects while their
        // shape is unchanged so a recording never holds a freed Tensor*, and
        // bump the generation when they really are re-allocated.
        const bool qkvChanged = mQ.get() == nullptr ||
                                mQ->length(0) != batch || mQ->length(1) != seqLen ||
                                mQ->length(2) != H || mQ->length(3) != dk ||
                                mV->length(3) != dv;
        if (qkvChanged) {
            mQ.reset(Tensor::createDevice<float>({batch, seqLen, H, dk}));
            mK.reset(Tensor::createDevice<float>({batch, seqLen, H, dk}));
            mV.reset(Tensor::createDevice<float>({batch, seqLen, H, dv}));
            mResizeGeneration++;
        }
        gotQ = success && backend()->onAcquireBuffer(mQ.get(), Backend::DYNAMIC);
        gotK = gotQ && backend()->onAcquireBuffer(mK.get(), Backend::DYNAMIC);
        gotV = gotK && backend()->onAcquireBuffer(mV.get(), Backend::DYNAMIC);
        success = gotV;
    }
    if (gotV) {
        backend()->onReleaseBuffer(mV.get(), Backend::DYNAMIC);
    }
    if (gotK) {
        backend()->onReleaseBuffer(mK.get(), Backend::DYNAMIC);
    }
    if (gotQ) {
        backend()->onReleaseBuffer(mQ.get(), Backend::DYNAMIC);
    }
    if (gotChunkStats) {
        backend()->onReleaseBuffer(mChunkStats.get(), Backend::DYNAMIC);
    }
    if (gotConvOut) {
        backend()->onReleaseBuffer(mConvOut.get(), Backend::DYNAMIC);
    }
    if (!success) return OUT_OF_MEMORY;

    return NO_ERROR;
}

ErrorCode MetalLinearAttention::onBeforeExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto* sequence = SequenceStatePolicy::fromBackend(backend());
    const bool loadingFromDisk = sequence != nullptr && sequence->loadsPrefix();
    RecurrentStatePolicy::Step history;
    const auto historyCode = RecurrentStatePolicy::resolveStep(backend(), loadingFromDisk, history, mStateCache->mPendingLen);
    if (historyCode != NO_ERROR) {
        return historyCode;
    }
    auto mtbn = static_cast<MetalBackend*>(backend());
    const bool verify = sequence != nullptr && history.verifyLength > 0;
    if (verify && mAttentionType == "short_conv") {
        MNN_ERROR("MetalLinearAttention: short_conv does not support speculative rollback\n");
        return NOT_SUPPORT;
    }
    const bool reset = sequence != nullptr && history.reset && !loadingFromDisk;
    id<MTLCommandBuffer> command = nil;
    if (sequence != nullptr) {
        // MetalBackend uses the same command buffer for copies and network encodes.
        command = mtbn->getCommandBufferForBufferCopy();
        id<MTLCommandBuffer> lastUse = mStateCache->mLastStateUse;
        // Clones share the state but may use different queues. A host reset,
        // pending-slot replacement, or verify parameter write also needs the
        // previous GPU use to finish, even on the same queue.
        if (lastUse != nil && lastUse != command &&
            (lastUse.commandQueue != command.commandQueue || reset || loadingFromDisk || verify || mStateCache->mLastUsedPending)) {
            if (lastUse.status < MTLCommandBufferStatusCompleted) {
                [lastUse waitUntilCompleted];
            }
            if (lastUse.error != nil) {
                MNN_ERROR("MetalLinearAttention: previous state command buffer failed\n");
                return NO_EXECUTION;
            }
        }
    }
    // The verify tag and ping-pong index can both change without a resize.
    // Allocate before any reset/commit of the old state.
    if (verify) {
        if (mVerifyFusedSGPipeline == nil) {
            MNN_ERROR("MetalLinearAttention: speculative verify needs the simdgroup verify kernel\n");
            return NOT_SUPPORT;
        }
        int batch = 0, convDim = 0, seqLen = 0;
        linearAttentionDims(inputs[0], batch, convDim, seqLen);
        if (seqLen != history.verifyLength) {
            MNN_ERROR("MetalLinearAttention: seq_len %d does not match verifyLength %d\n", seqLen, history.verifyLength);
            return INPUT_DATA_ERROR;
        }
        auto& write = mStateCache->mPending[1 - mStateCache->mPendingIdx];
        const auto code = growPendingBlock(backend(), write, batch, convDim, seqLen, mNumVHeads, mHeadKDim, mHeadVDim);
        if (code != NO_ERROR) {
            return code;
        }
    }
    // Reset before the base class encodes or replays: replay skips onEncode, and onResize is skipped on equal shapes.
    if (reset) {
        const int bytesPerElement = mtbn->useFp16InsteadFp32() ? 2 : 4;
        SequenceStatePolicy::stageInt(sequence, mStateCache->mPendingLen, 0);
        for (const auto& state : {mStateCache->mConvState, mStateCache->mRecurrentState}) {
            if (state.get() != nullptr) {
                ::memset(metalStatePtr(state), 0, (size_t)state->elementSize() * bytesPerElement);
            }
        }
    }
    if (sequence != nullptr && !sequence->prefixFileName.empty() &&
        sequence->prefixAction != SequenceStatePolicy::PrefixAction::None) {
        // Capture once per session; later chunks must retain the same layer's files.
        if (history.reset) {
            mStateCache->mPrefixLayerIndex = sequence->takePrefixLayer();
        }
        if (sequence->prefixAction == SequenceStatePolicy::PrefixAction::Load) {
            if (mStateCache->mPrefixLayerIndex < 0) {
                MNN_ERROR("MetalLinearAttention: cannot load prefix cache without a captured layer index\n");
                return INPUT_DATA_ERROR;
            }
            auto mtbn = static_cast<MetalBackend*>(backend());
            const int bytesPerElement = mtbn->useFp16InsteadFp32() ? 2 : 4;
            const std::string basePath = MNNFilePathConcat(mPrefixCacheDir, sequence->prefixFileName) + "_" +
                                         std::to_string(mStateCache->mPrefixLayerIndex);
            const std::string paths[] = {basePath + ".k", basePath + ".v"};
            const std::shared_ptr<Tensor> states[] = {mStateCache->mConvState, mStateCache->mRecurrentState};
            const int stateCount = states[1] != nullptr ? 2 : 1;
            size_t stateBytes[2] = {0, 0};
            void* mappings[2] = {nullptr, nullptr};
            ErrorCode code = NO_ERROR;
            for (int i = 0; i < stateCount; ++i) {
                stateBytes[i] = (size_t)states[i]->elementSize() * bytesPerElement;
                auto fd = MNNOpenFile(paths[i].c_str(), MNN_FILE_READ);
                if (fd == INVALID_FILE) {
                    MNN_ERROR("MetalLinearAttention: failed to open prefix cache file: %s\n", paths[i].c_str());
                    code = FILE_OPEN_FAILED;
                    break;
                }
                const size_t fileBytes = MNNGetFileSize(fd);
                if (fileBytes != stateBytes[i]) {
                    MNN_ERROR("MetalLinearAttention: prefix cache size mismatch: %s, actual=%zu expected=%zu\n",
                              paths[i].c_str(), fileBytes, stateBytes[i]);
                    MNNCloseFile(fd);
                    code = INPUT_DATA_ERROR;
                    break;
                }
                mappings[i] = MNNMmapFile(fd, stateBytes[i], true);
                MNNCloseFile(fd);
                if (mappings[i] == nullptr) {
                    MNN_ERROR("MetalLinearAttention: failed to map prefix cache file: %s\n", paths[i].c_str());
                    code = OUT_OF_MEMORY;
                    break;
                }
            }
            // Do not replace either live state unless the complete layer can be restored.
            for (int i = 0; i < stateCount; ++i) {
                if (mappings[i] != nullptr) {
                    if (code == NO_ERROR) {
                        ::memcpy(metalStatePtr(states[i]), mappings[i], stateBytes[i]);
                    }
                    MNNUnmapFile(mappings[i], stateBytes[i]);
                }
            }
            if (code != NO_ERROR) {
                return code;
            }
            SequenceStatePolicy::stageInt(sequence, mStateCache->mPendingLen, 0);
        } else if (mStateCache->mPrefixLayerIndex >= 0) {
            const std::string basePath = MNNFilePathConcat(mPrefixCacheDir, sequence->prefixFileName) + "_" +
                                         std::to_string(mStateCache->mPrefixLayerIndex);
            // A failed later chunk must not leave the earlier chunk eligible for publication.
            for (const char* suffix : {"_sync.k", "_sync.v", ".k", ".v"}) {
                const auto path = basePath + suffix;
                auto code = MNNRemoveFile(path.c_str());
                if (code != NO_ERROR && code != FILE_NOT_EXIST) {
                    MNN_ERROR("MetalLinearAttention: failed to invalidate prefix cache file: %s\n", path.c_str());
                    return code;
                }
            }
        }
    }
    if (command != nil) {
        mStateCache->mLastStateUse = command;
        mStateCache->mLastUsedPending = verify || mStateCache->mPendingLen > 0;
    }
    return NO_ERROR;
}

void MetalLinearAttention::onEncode(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs, id<MTLComputeCommandEncoder> encoder) {
    auto* sequence = SequenceStatePolicy::fromBackend(backend());
    const bool loadingFromDisk = sequence != nullptr && sequence->loadsPrefix();
    RecurrentStatePolicy::Step history;
    const auto historyCode = RecurrentStatePolicy::resolveStep(backend(), loadingFromDisk, history, mStateCache->mPendingLen);
    if (historyCode != NO_ERROR) {
        mEncodeStatus = historyCode;
        return;
    }
    mRecordedGeneration = mResizeGeneration;
    auto qkv = inputs[0];
    int batch = 0, convDim = 0, seqLen = 0;
    linearAttentionDims(qkv, batch, convDim, seqLen);

    if (sequence != nullptr && sequence->savesPrefix()) {
        if (mStateCache->mPrefixLayerIndex < 0) {
            MNN_ERROR("MetalLinearAttention: prefix write skipped, no layer index captured (previous=%d removed=%d)\n",
                      sequence->currentLength, history.removedLen);
        } else {
            auto mtbn = static_cast<MetalBackend *>(backend());
            const int bytesPerElement = mtbn->useFp16InsteadFp32() ? 2 : 4;
            const std::string basePath = MNNFilePathConcat(mPrefixCacheDir, sequence->prefixFileName) + "_" +
                                         std::to_string(mStateCache->mPrefixLayerIndex);
            if (!MNNCreateDir(mPrefixCacheDir.c_str())) {
                MNN_ERROR("MetalLinearAttention: failed to create prefix cache directory: %s\n", mPrefixCacheDir.c_str());
            } else {
                // The command buffer belongs to the backend. Capture the tensors, not the cache that owns it.
                auto conv = mStateCache->mConvState;
                auto recurrent = mStateCache->mRecurrentState;
                mtbn->addCompletedHandler(^(id<MTLCommandBuffer> buffer) {
                    if (buffer.status != MTLCommandBufferStatusCompleted) {
                        MNN_ERROR("MetalLinearAttention: prefix save skipped, command buffer status=%ld\n",
                                  (long)buffer.status);
                        return;
                    }
                    const std::string paths[] = {basePath + ".k", basePath + ".v"};
                    const std::shared_ptr<Tensor> states[] = {conv, recurrent};
                    const int stateCount = states[1] != nullptr ? 2 : 1;
                    std::string tempPaths[2];
                    bool saved = true;
                    for (int i = 0; i < stateCount; ++i) {
                        const auto pattern = paths[i] + ".XXXXXX";
                        std::vector<char> name(pattern.begin(), pattern.end());
                        name.push_back('\0');
                        auto fd = mkstemp(name.data());
                        if (fd == INVALID_FILE) {
                            MNN_ERROR("MetalLinearAttention: failed to create prefix temp file for: %s\n", paths[i].c_str());
                            saved = false;
                            break;
                        }
                        tempPaths[i] = name.data();
                        const size_t bytes = (size_t)states[i]->elementSize() * bytesPerElement;
                        auto code = MNNSetFileSize(fd, bytes);
                        void* mapping = code == NO_ERROR ? MNNMmapFile(fd, bytes) : nullptr;
                        if (mapping != nullptr) {
                            ::memcpy(mapping, metalStatePtr(states[i]), bytes);
                            code = MNNMmapSync(mapping, bytes);
                            auto unmapCode = MNNUnmapFile(mapping, bytes);
                            saved = code == NO_ERROR && unmapCode == NO_ERROR;
                        } else {
                            saved = false;
                        }
                        auto closeCode = MNNCloseFile(fd);
                        saved = saved && closeCode == NO_ERROR;
                        if (!saved) {
                            MNN_ERROR("MetalLinearAttention: failed to write/sync/close prefix temp file: %s\n",
                                      tempPaths[i].c_str());
                            break;
                        }
                    }
                    if (saved) {
                        // Publish .k last: every valid layer requires it, including short_conv.
                        for (int i = stateCount - 1; i >= 0; --i) {
                            if (std::rename(tempPaths[i].c_str(), paths[i].c_str()) != 0) {
                                MNN_ERROR("MetalLinearAttention: failed to publish prefix cache file: %s\n", paths[i].c_str());
                                break;
                            }
                        }
                    }
                    for (const auto& path : tempPaths) {
                        if (!path.empty()) {
                            MNNRemoveFile(path.c_str());
                        }
                    }
                });
            }
        }
    }

    auto convWeight = inputs[linearAttentionWeightIndex(mAttentionType == "short_conv", inputs.size())];
    int K_conv = convWeight->length(2);
    int convStateSize = K_conv - 1;
    int H = mNumVHeads;
    int dk = mHeadKDim;
    int dv = mHeadVDim;
    int key_dim = mNumKHeads * dk;
    int val_dim = mNumVHeads * dv;
    int gqa_factor = (mNumVHeads > mNumKHeads) ? (mNumVHeads / mNumKHeads) : 1;
    Tensor* attentionOutput = outputs[0];

    // Update param buffer
    auto paramPtr = (LinearAttnParam *)mParamBuffer.contents;
    paramPtr->batch = batch;
    paramPtr->conv_dim = convDim;
    paramPtr->seq_len = seqLen;
    paramPtr->kernel_size = K_conv;
    paramPtr->conv_state_size = convStateSize;
    paramPtr->num_k_heads = mNumKHeads;
    paramPtr->num_v_heads = mNumVHeads;
    paramPtr->head_k_dim = dk;
    paramPtr->head_v_dim = dv;
    paramPtr->key_dim = key_dim;
    paramPtr->val_dim = val_dim;
    paramPtr->gqa_factor = gqa_factor;
    paramPtr->use_l2norm = mUseQKL2Norm ? 1 : 0;
    paramPtr->qkv_c4 = TensorUtils::getDescribe(inputs[0])->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ? 1 : 0;
    // gate/beta chain fold: bind the raw projections and let the kernels do
    // the chain math (bit 2 of gate_c4/beta_c4); constants travel in cst.
    const bool shortConv = mAttentionType == "short_conv";
    const Tensor* gateSrc = shortConv ? nullptr : (mFoldReq.gateFolded ? mFoldReq.rawA : inputs[1]);
    const Tensor* betaSrc = shortConv ? nullptr : (mFoldReq.betaFolded ? mFoldReq.rawB : inputs[2]);
    paramPtr->gate_c4 =
        (gateSrc && TensorUtils::getDescribe(gateSrc)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ? 1 : 0) |
        (mFoldReq.gateFolded ? 2 : 0);
    paramPtr->beta_c4 =
        (betaSrc && TensorUtils::getDescribe(betaSrc)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ? 1 : 0) |
        (mFoldReq.betaFolded ? 2 : 0);
    ::memset(paramPtr->gate_coef, 0, sizeof(paramPtr->gate_coef));
    ::memset(paramPtr->gate_bias, 0, sizeof(paramPtr->gate_bias));
    if (mFoldReq.gateFolded) {
        ::memcpy(paramPtr->gate_coef, mFoldReq.gateCoef.data(),
                 ALIMIN((int)mFoldReq.gateCoef.size(), kMaxFoldHeads) * sizeof(float));
        ::memcpy(paramPtr->gate_bias, mFoldReq.gateBias.data(),
                 ALIMIN((int)mFoldReq.gateBias.size(), kMaxFoldHeads) * sizeof(float));
    }
    paramPtr->output_c4 = TensorUtils::getDescribe(attentionOutput)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ? 1 : 0;
    paramPtr->q_scale = 1.0f / sqrtf((float)dk);

    // lazyMode defers this block's state update; commitLen replays the previous block's accepted prefix.
    const bool lazyMode = !shortConv && sequence != nullptr && history.verifyLength > 0;
    auto& readPending = mStateCache->mPending[mStateCache->mPendingIdx];
    const int writeIdx = 1 - mStateCache->mPendingIdx;
    auto& writePending = mStateCache->mPending[writeIdx];
    const int pendingLen = history.pendingLen;
    const int commitLen = history.commitLen;
    paramPtr->commit_len  = commitLen;
    paramPtr->pending_seq = pendingLen > 0 ? pendingLen : 1;
    paramPtr->lazy_mode   = lazyMode ? 1 : 0;

    if (mAttentionType == "short_conv") {
        int total = batch * mHeadVDim * seqLen;
        NSUInteger threadGroupSize = MIN((NSUInteger)256, mShortConvPipeline.maxTotalThreadsPerThreadgroup);
        threadGroupSize = MIN(threadGroupSize, (NSUInteger)total);

        [encoder setComputePipelineState:mShortConvPipeline];
        MetalBackend::setTensor(inputs[0], encoder, 0);
        MetalBackend::setTensor(mStateCache->mConvState.get(), encoder, 1);
        MetalBackend::setTensor(convWeight, encoder, 2);
        MetalBackend::setTensor(mConvOut.get(), encoder, 3);
        [encoder setBuffer:mParamBuffer offset:0 atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake((total + threadGroupSize - 1) / threadGroupSize, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threadGroupSize, 1, 1)];

        if (convStateSize > 0) {
            int stateTotal = batch * mHeadVDim * convStateSize;
            NSUInteger stateThreadGroupSize =
                MIN((NSUInteger)256, mShortConvStateUpdatePipeline.maxTotalThreadsPerThreadgroup);
            stateThreadGroupSize = MIN(stateThreadGroupSize, (NSUInteger)stateTotal);
            [encoder setComputePipelineState:mShortConvStateUpdatePipeline];
            MetalBackend::setTensor(inputs[0], encoder, 0);
            MetalBackend::setTensor(mStateCache->mConvState.get(), encoder, 1);
            [encoder setBuffer:mParamBuffer offset:0 atIndex:2];
            [encoder dispatchThreadgroups:MTLSizeMake((stateTotal + stateThreadGroupSize - 1) / stateThreadGroupSize,
                                                       1, 1)
                    threadsPerThreadgroup:MTLSizeMake(stateThreadGroupSize, 1, 1)];
        }

        [encoder setComputePipelineState:mShortConvOutputPipeline];
        MetalBackend::setTensor(inputs[0], encoder, 0);
        MetalBackend::setTensor(mConvOut.get(), encoder, 1);
        MetalBackend::setTensor(attentionOutput, encoder, 2);
        [encoder setBuffer:mParamBuffer offset:0 atIndex:3];
        NSUInteger outputThreadGroupSize =
            MIN((NSUInteger)256, mShortConvOutputPipeline.maxTotalThreadsPerThreadgroup);
        outputThreadGroupSize = MIN(outputThreadGroupSize, (NSUInteger)total);
        [encoder dispatchThreadgroups:MTLSizeMake((total + outputThreadGroupSize - 1) / outputThreadGroupSize, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(outputThreadGroupSize, 1, 1)];
        return;
    }

    // Advance the conv state over the accepted prefix of the pending block.
    auto encodeConvCommit = [&](id<MTLBuffer> param) {
        [encoder setComputePipelineState:mConvCommitPipeline];
        MetalBackend::setTensor(readPending.qkvRaw.get(), encoder, 0);
        MetalBackend::setTensor(mStateCache->mConvState.get(), encoder, 1);
        [encoder setBuffer:param offset:0 atIndex:2];
        int total = batch * convDim;
        NSUInteger tg = MIN((NSUInteger)256, mConvCommitPipeline.maxTotalThreadsPerThreadgroup);
        tg = MIN(tg, (NSUInteger)total);
        [encoder dispatchThreadgroups:MTLSizeMake((total + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    };
    // Ping-pong: the prologue reads the previous block's set while the new block goes to the other.
    auto encodeVerifyFused = [&](id<MTLBuffer> param, bool flush) {
        // Metal requires all bindings. For an empty read (or flush's empty
        // write), alias the live slot; the shader cannot access the unused side.
        auto& src = commitLen > 0 ? readPending : writePending;
        auto& dst = flush ? readPending : writePending;
        [encoder setComputePipelineState:mVerifyFusedSGPipeline];
        MetalBackend::setTensor(mConvOut.get(), encoder, 0);
        MetalBackend::setTensor(gateSrc, encoder, 1);
        MetalBackend::setTensor(betaSrc, encoder, 2);
        MetalBackend::setTensor(mStateCache->mRecurrentState.get(), encoder, 3);
        MetalBackend::setTensor(attentionOutput, encoder, 4);
        [encoder setBuffer:param offset:0 atIndex:5];
        MetalBackend::setTensor(dst.k.get(), encoder, 6);
        MetalBackend::setTensor(dst.v.get(), encoder, 7);
        MetalBackend::setTensor(dst.gate.get(), encoder, 8);
        MetalBackend::setTensor(dst.beta.get(), encoder, 9);
        MetalBackend::setTensor(src.k.get(), encoder, 10);
        MetalBackend::setTensor(src.v.get(), encoder, 11);
        MetalBackend::setTensor(src.gate.get(), encoder, 12);
        MetalBackend::setTensor(src.beta.get(), encoder, 13);
        const int simdgroupsPerTG = 4;
        int totalSimdgroups = batch * H * dv;
        [encoder dispatchThreadgroups:MTLSizeMake((totalSimdgroups + simdgroupsPerTG - 1) / simdgroupsPerTG, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(simdgroupsPerTG * 32, 1, 1)];
    };

    // A pending block reaching a non-verify forward must commit before anything reads the state.
    if (!lazyMode && pendingLen > 0) {
        if (commitLen > 0 && nil != mVerifyFusedSGPipeline) {
            auto flushPtr = (LinearAttnParam *)mParamBufferFlush.contents;
            *flushPtr = *paramPtr;
            flushPtr->seq_len   = 0;
            flushPtr->lazy_mode = 0;
            encodeConvCommit(mParamBufferFlush);
            encodeVerifyFused(mParamBufferFlush, true);
        }
        SequenceStatePolicy::stageInt(sequence, mStateCache->mPendingLen, 0);
    }

    // Must precede the conv, which reads the state as left padding for the new block.
    if (lazyMode && commitLen > 0) {
        encodeConvCommit(mParamBuffer);
    }

    const bool fuseDecodeConvState =
        seqLen == 1 && convStateSize > 0 && !lazyMode && mConvSiluStateDecodePipeline != nil;

    // ── Fixed head: Conv1D + SiLU (always run) ────────────────────────
    {
        // Long blocks amortize the 4-position rolling window; below that the
        // scalar kernel's 4x wider grid matters more than its redundant loads.
        const bool useRow4 = !fuseDecodeConvState && seqLen >= 32 && mConvSiluRow4Pipeline != nil;
        id<MTLComputePipelineState> convPipeline =
            fuseDecodeConvState ? mConvSiluStateDecodePipeline
                                : (useRow4 ? mConvSiluRow4Pipeline : mConvSiluPipeline);
        [encoder setComputePipelineState:convPipeline];
        MetalBackend::setTensor(inputs[0], encoder, 0);                              // qkv
        MetalBackend::setTensor(mStateCache->mConvState.get(), encoder, 1);          // conv_state
        MetalBackend::setTensor(inputs[3], encoder, 2);                              // conv_weight
        MetalBackend::setTensor(mConvOut.get(), encoder, 3);                         // conv_out
        [encoder setBuffer:mParamBuffer offset:0 atIndex:4];

        int totalConvSilu = batch * convDim * seqLen;
        if (fuseDecodeConvState) {
            totalConvSilu = batch * convDim;
        } else if (useRow4) {
            totalConvSilu = batch * convDim * ((seqLen + 3) / 4);
        }
        NSUInteger threadGroupSize = MIN((NSUInteger)256, convPipeline.maxTotalThreadsPerThreadgroup);
        threadGroupSize = MIN(threadGroupSize, (NSUInteger)totalConvSilu);
        [encoder dispatchThreadgroups:MTLSizeMake((totalConvSilu + threadGroupSize - 1) / threadGroupSize, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threadGroupSize, 1, 1)];
    }
    // Save the new block's raw qkv instead of updating the conv state in place.
    if (lazyMode) {
        [encoder setComputePipelineState:mQKVRawSavePipeline];
        MetalBackend::setTensor(inputs[0], encoder, 0);
        MetalBackend::setTensor(writePending.qkvRaw.get(), encoder, 1);
        [encoder setBuffer:mParamBuffer offset:0 atIndex:2];
        int totalSave = batch * convDim * seqLen;
        NSUInteger tgS = MIN((NSUInteger)256, mQKVRawSavePipeline.maxTotalThreadsPerThreadgroup);
        tgS = MIN(tgS, (NSUInteger)totalSave);
        [encoder dispatchThreadgroups:MTLSizeMake((totalSave + tgS - 1) / tgS, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tgS, 1, 1)];
    }
    if (convStateSize > 0 && !fuseDecodeConvState && !lazyMode) {
        [encoder setComputePipelineState:mConvStateUpdatePipeline];
        MetalBackend::setTensor(inputs[0], encoder, 0);
        MetalBackend::setTensor(mStateCache->mConvState.get(), encoder, 1);
        [encoder setBuffer:mParamBuffer offset:0 atIndex:2];

        int totalUpdate = batch * convDim;
        NSUInteger threadGroupSize = MIN((NSUInteger)256, mConvStateUpdatePipeline.maxTotalThreadsPerThreadgroup);
        threadGroupSize = MIN(threadGroupSize, (NSUInteger)totalUpdate);
        [encoder dispatchThreadgroups:MTLSizeMake((totalUpdate + threadGroupSize - 1) / threadGroupSize, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threadGroupSize, 1, 1)];
    }

    // ── Variable tail: pick optimal path by seqLen ────────────────────
    // Priority within each branch: prefer *_align/flash > baseline > fallback.
    const bool scanPrefill = mUseSimdGroupOpt && !mUseFlashChunk &&
                             (mGatedDeltaRuleSGV4Pipeline != nil ||
                              mGatedDeltaRuleSGV2Pipeline != nil) && seqLen >= 16;
    if (lazyMode) {
        encodeVerifyFused(mParamBuffer, false);
        SequenceStatePolicy::stageInt(sequence, mStateCache->mPendingLen, seqLen);
        SequenceStatePolicy::stageInt(sequence, mStateCache->mPendingIdx, writeIdx);
    } else if (mUseSimdGroupOpt && seqLen < 16) {
        // ── Decode (L=1) and short prefill (2<=L<16) — the fused kernels loop
        //    over L internally. Priority: fused_sg_tg (decode only) >
        //    fused_sg_align > fused_sg. ──
        id<MTLComputePipelineState> decodePipe = mGatedDeltaRuleFusedSGPipeline;
        const bool preferTG = H < 16 && seqLen == 1;
        if (mFusedSGTGPipeline != nil && preferTG) {
            decodePipe = mFusedSGTGPipeline;
        } else if (mFusedSGAlignPipeline != nil) {
            decodePipe = mFusedSGAlignPipeline;
        }
        [encoder setComputePipelineState:decodePipe];
        MetalBackend::setTensor(mConvOut.get(), encoder, 0);                              // conv_out
        MetalBackend::setTensor(gateSrc, encoder, 1);                                  // gate
        MetalBackend::setTensor(betaSrc, encoder, 2);                                  // beta
        MetalBackend::setTensor(mStateCache->mRecurrentState.get(), encoder, 3);          // recurrent_state
        MetalBackend::setTensor(attentionOutput, encoder, 4);                             // attn_out
        [encoder setBuffer:mParamBuffer offset:0 atIndex:5];
        const int simdgroupsPerTG = decodePipe == mFusedSGTGPipeline ? mFusedSGTGSimds :
                                    (decodePipe == mFusedSGAlignPipeline ? mFusedSGAlignSimds : 4);
        int totalSimdgroups = batch * H * dv;
        NSUInteger threadGroupSize = simdgroupsPerTG * 32;
        int numThreadgroups = (totalSimdgroups + simdgroupsPerTG - 1) / simdgroupsPerTG;
        [encoder dispatchThreadgroups:MTLSizeMake(numThreadgroups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threadGroupSize, 1, 1)];
    } else if (mUseSimdGroupOpt && seqLen >= 64 && mUseFlashChunk) {
        // ── Chunk-parallel A/P prep, followed by chunk-sequential scan ──
        const int numChunks = (seqLen + 63) / 64;
        [encoder setComputePipelineState:mFlashChunkPrepPipeline];
        MetalBackend::setTensor(mConvOut.get(), encoder, 0);
        MetalBackend::setTensor(gateSrc, encoder, 1);
        MetalBackend::setTensor(betaSrc, encoder, 2);
        MetalBackend::setTensor(attentionOutput, encoder, 3);
        [encoder setBuffer:mParamBuffer offset:0 atIndex:4];
        MetalBackend::setTensor(mChunkStats.get(), encoder, 5);
        [encoder dispatchThreadgroups:MTLSizeMake(numChunks, batch * H, 1)
                threadsPerThreadgroup:MTLSizeMake(32, mFlashSimdsPerTG, 1)];

        [encoder setComputePipelineState:mFlashChunkScanPipeline];
        MetalBackend::setTensor(mConvOut.get(), encoder, 0);
        MetalBackend::setTensor(mStateCache->mRecurrentState.get(), encoder, 1);
        MetalBackend::setTensor(attentionOutput, encoder, 2);
        [encoder setBuffer:mParamBuffer offset:0 atIndex:3];
        MetalBackend::setTensor(mChunkStats.get(), encoder, 4);
        [encoder dispatchThreadgroups:MTLSizeMake(dv / mFlashDvBlock, batch * H, 1)
                threadsPerThreadgroup:MTLSizeMake(32, mFlashSimdsPerTG, 1)];
    } else if (mUseSimdGroupOpt && seqLen >= 16 && mUseFlashChunkSGMM && !scanPrefill) {
        // ── simdgroup_matrix chunk prefill (L>=16, non-tensor-API) ────
        [encoder setComputePipelineState:mFlashChunkSGMMPipeline];
        MetalBackend::setTensor(mConvOut.get(), encoder, 0);
        MetalBackend::setTensor(gateSrc, encoder, 1);
        MetalBackend::setTensor(betaSrc, encoder, 2);
        MetalBackend::setTensor(mStateCache->mRecurrentState.get(), encoder, 3);
        MetalBackend::setTensor(attentionOutput, encoder, 4);
        [encoder setBuffer:mParamBuffer offset:0 atIndex:5];

        int numThreadgroups = batch * H * (dv / mSgmmDvBlock);
        NSUInteger threadGroupSize = (NSUInteger)(mSgmmSimdsPerTG * 32);
        [encoder dispatchThreadgroups:MTLSizeMake(numThreadgroups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threadGroupSize, 1, 1)];
    } else if (mUseSimdGroupOpt && seqLen >= 32 && mUseFusedChunkSG && !scanPrefill) {
        // ── Long prefill (L>=32) w/o tensor_ops: fused_chunk_sg ──────
        [encoder setComputePipelineState:mFusedChunkSGPipeline];
        MetalBackend::setTensor(mConvOut.get(), encoder, 0);
        MetalBackend::setTensor(gateSrc, encoder, 1);
        MetalBackend::setTensor(betaSrc, encoder, 2);
        MetalBackend::setTensor(mStateCache->mRecurrentState.get(), encoder, 3);
        MetalBackend::setTensor(attentionOutput, encoder, 4);
        [encoder setBuffer:mParamBuffer offset:0 atIndex:5];

        int simdsPerTG = mChunkTGThreads / 32;
        int numThreadgroups = batch * H * (dv / simdsPerTG);
        [encoder dispatchThreadgroups:MTLSizeMake(numThreadgroups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)mChunkTGThreads, 1, 1)];
    } else {
        // ── Short prefill (2<=L<16), or long prefill w/o SG fused path:
        //     unfused two-stage: qkv_prep_sg (or scalar) + delta_rule_sg (or scalar) ──

        // Kernel: QKV prep — prefer simdgroup version
        if (mQKVPrepSGPipeline != nil) {
            [encoder setComputePipelineState:mQKVPrepSGPipeline];
            MetalBackend::setTensor(mConvOut.get(), encoder, 0);
            MetalBackend::setTensor(mQ.get(), encoder, 1);
            MetalBackend::setTensor(mK.get(), encoder, 2);
            MetalBackend::setTensor(mV.get(), encoder, 3);
            [encoder setBuffer:mParamBuffer offset:0 atIndex:4];

            int total = batch * seqLen * H;
            const int simdgroupsPerTG = 4;
            int numTG = (total + simdgroupsPerTG - 1) / simdgroupsPerTG;
            [encoder dispatchThreadgroups:MTLSizeMake(numTG, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(simdgroupsPerTG * 32, 1, 1)];
        } else {
            [encoder setComputePipelineState:mQKVPrepPipeline];
            MetalBackend::setTensor(mConvOut.get(), encoder, 0);
            MetalBackend::setTensor(mQ.get(), encoder, 1);
            MetalBackend::setTensor(mK.get(), encoder, 2);
            MetalBackend::setTensor(mV.get(), encoder, 3);
            [encoder setBuffer:mParamBuffer offset:0 atIndex:4];

            int totalPrep = batch * seqLen * H;
            NSUInteger threadGroupSize = MIN((NSUInteger)256, mQKVPrepPipeline.maxTotalThreadsPerThreadgroup);
            threadGroupSize = MIN(threadGroupSize, (NSUInteger)totalPrep);
            [encoder dispatchThreadgroups:MTLSizeMake((totalPrep + threadGroupSize - 1) / threadGroupSize, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(threadGroupSize, 1, 1)];
        }

        // Kernel: Delta rule
        if (mUseSimdGroupOpt) {
            id<MTLComputePipelineState> deltaPipe =
                (mGatedDeltaRuleSGV4Pipeline != nil) ? mGatedDeltaRuleSGV4Pipeline :
                (mGatedDeltaRuleSGV2Pipeline != nil) ? mGatedDeltaRuleSGV2Pipeline :
                                                     mGatedDeltaRuleSGPipeline;
            [encoder setComputePipelineState:deltaPipe];
            MetalBackend::setTensor(mQ.get(), encoder, 0);
            MetalBackend::setTensor(mK.get(), encoder, 1);
            MetalBackend::setTensor(mV.get(), encoder, 2);
            MetalBackend::setTensor(gateSrc, encoder, 3);
            MetalBackend::setTensor(betaSrc, encoder, 4);
            MetalBackend::setTensor(mStateCache->mRecurrentState.get(), encoder, 5);
            MetalBackend::setTensor(attentionOutput, encoder, 6);
            [encoder setBuffer:mParamBuffer offset:0 atIndex:7];

            const int simdgroupsPerTG = 4;
            int totalSimdgroups = batch * H * dv;
            NSUInteger threadGroupSize = simdgroupsPerTG * 32;
            int numThreadgroups = (totalSimdgroups + simdgroupsPerTG - 1) / simdgroupsPerTG;
            [encoder dispatchThreadgroups:MTLSizeMake(numThreadgroups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(threadGroupSize, 1, 1)];
        } else {
            [encoder setComputePipelineState:mGatedDeltaRulePipeline];
            MetalBackend::setTensor(mQ.get(), encoder, 0);
            MetalBackend::setTensor(mK.get(), encoder, 1);
            MetalBackend::setTensor(mV.get(), encoder, 2);
            MetalBackend::setTensor(gateSrc, encoder, 3);
            MetalBackend::setTensor(betaSrc, encoder, 4);
            MetalBackend::setTensor(mStateCache->mRecurrentState.get(), encoder, 5);
            MetalBackend::setTensor(attentionOutput, encoder, 6);
            [encoder setBuffer:mParamBuffer offset:0 atIndex:7];

            int total = batch * H * dv;
            NSUInteger threadGroupSize = MIN((NSUInteger)256, mGatedDeltaRulePipeline.maxTotalThreadsPerThreadgroup);
            threadGroupSize = MIN(threadGroupSize, (NSUInteger)total);
            [encoder dispatchThreadgroups:MTLSizeMake((total + threadGroupSize - 1) / threadGroupSize, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(threadGroupSize, 1, 1)];
        }
    }
}

bool MetalLinearAttention::onBindState(StateEntry& entry) {
    auto view = [](void* state, Backend* backend, AttentionPrefixView& output) {
        const auto& cache = *static_cast<MetalStateCache*>(state);
        if (!cache.mConvState || cache.mPendingLen != 0) {
            return false;
        }
        const size_t bytes = static_cast<MetalBackend*>(backend)->useFp16InsteadFp32() ? 2 : 4;
        output.key = metalStatePtr(cache.mConvState);
        output.keyBytes = cache.mConvState->elementSize() * bytes;
        if (cache.mRecurrentState) {
            output.value = metalStatePtr(cache.mRecurrentState);
            output.valueBytes = cache.mRecurrentState->elementSize() * bytes;
        }
        return true;
    };
    auto transfer = [](void* ptr, Backend* backend, LinearCheckpoint& saved, bool restore) {
        auto& cache = *static_cast<MetalStateCache*>(ptr);
        // Decode clones may submit on a different queue from the allocating backend.
        id<MTLCommandBuffer> last = cache.mLastStateUse;
        if (last && last.status >= MTLCommandBufferStatusCommitted && last.status < MTLCommandBufferStatusCompleted) {
            [last waitUntilCompleted];
        }
        if ((last && last.status != MTLCommandBufferStatusCompleted) || (!restore && cache.mPendingLen != 0) ||
            !LinearCheckpoint::transfer<MetalStateCache>(ptr, backend, saved, restore)) {
            return false;
        }
        if (restore) {
            cache.mPendingLen = 0;
        }
        return true;
    };
    static const AttentionStateOps gated(view, transfer, true);
    static const AttentionStateOps other(view, transfer);
    return entry.acquireStorage(mStateCache, mAttentionType == "gated_delta_rule" ? &gated : &other);
}

bool MetalLinearAttention::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (nullptr == dst) {
        return true;
    }
    auto tmp = new MetalLinearAttention(bn, op);
    *dst = tmp;
    MNN_METAL_PROFILE_REGISTER_CLONE(bn, op, *dst);
    return true;
}

class MetalLinearAttentionCreator : public MetalBackend::Creator {
public:
    virtual Execution *onCreate(const std::vector<Tensor *> &inputs, const MNN::Op *op,
                                Backend *backend, const std::vector<Tensor *> &outputs) const {
        return new MetalLinearAttention(backend, op);
    }
};
REGISTER_METAL_OP_TRANSFORMER_CREATOR(MetalLinearAttentionCreator, OpType_LinearAttention);

} // namespace MNN

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
#endif /* MNN_METAL_ENABLED */
