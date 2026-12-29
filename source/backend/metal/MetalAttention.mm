//
//  MetalAttention.mm
//  MNN
//
//  Created by MNN on b'2024/04/29'.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#import "MetalCast.hpp"
#import "MNNMetalContext.h"
#import "MetalAttentionShader.hpp"
#import "MetalFlashAttnShader.hpp"
#import "MetalSoftmaxShader.hpp"
#import "MetalAttention.hpp"
#import "MetalEnv.hpp"
#include "core/StatePolicies.hpp"
#include "core/AttentionCommon.hpp"
#include "core/AttentionState.hpp"
#include "core/TensorUtils.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>

#if MNN_METAL_ENABLED
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
namespace MNN {

static constexpr int kSdpaKvBlock = 512;
static constexpr int kSdpaMinKv = 2;
// Online softmax rounds P to E4M3 per KV tile. Keep the numerical boundary
// shared by plan selection and prefix-cache pipeline preparation.
static constexpr int kFp8Kv64MinLength = 1024;
static constexpr int kSdpaTwoPassMinKv = 2048;

AttentionBufExecution::AttentionBufExecution(Backend* backend, bool kvCache, bool outputC4,
                                             std::shared_ptr<KVQuantParameter> kvQuantParam)
    : MetalExecution(backend),
      mKVCache(kvCache),
      mOutputC4(outputC4),
      mKVQuantParameter(kvQuantParam) {
    _init();
}
void AttentionBufExecution::_init() {
    auto mtbn = static_cast<MetalBackend*>(backend());

    mTempQK.reset(Tensor::createDevice<float>({0, 0}));
    mTempSoftMax.reset(Tensor::createDevice<float>({0, 0}));

    mKvDirOnDisk = mKVCache && !mtbn->getRuntime()->hint().kvcacheDirPath.empty();
    mKvInDisk = mKvDirOnDisk;
}

bool AttentionBufExecution::onBindState(StateEntry& entry) {
    auto previous = mKVStorage;
    static const AttentionStateOps ops([](void* state, Backend*, AttentionPrefixView& output) {
        return static_cast<MetalKVCache*>(state)->prefixView(output);
    });
    if (!mKVCache || !entry.acquireStorage(mKVStorage, createKVStorage<MetalKVCache>, &ops)) {
        return false;
    }
    if (previous.get() != mKVStorage.get()) {
        if (previous) {
            previous->removeReplayUser(this);
        }
        mKVStorage->addReplayUser(this);
    }
    return true;
}

AttentionBufExecution::~AttentionBufExecution() {
    if (mKVStorage) {
        mKVStorage->removeReplayUser(this);
    }
}

void AttentionBufExecution::invalidateReplay() {
    MetalExecution::invalidateReplay();
    mLastKTensor = nullptr;
    mLastVTensor = nullptr;
    mLastSdpaPartials = nullptr;
    mLastKScaleBuffer = nil;
    mLastVScaleBuffer = nil;
}

ErrorCode AttentionBufExecution::compilePipelines(const std::vector<Tensor*>& inputs) {
    auto mtbn = static_cast<MetalBackend*>(backend());
    auto rt = (MetalRuntime*)mtbn->runtime();
    auto context = (__bridge MNNMetalContext*)mtbn->context();

    auto seq_len = inputs[0]->length(1);
    int group_size = inputs[0]->length(2) / inputs[1]->length(2);
    std::string group_str = std::to_string(group_size);

    std::string ftype = "float";
    std::string ftype4 = "float4";
    if (mtbn->useFp16InsteadFp32()) {
        ftype = "half";
        ftype4 = "half4";
    }
    const bool staticQuantK = mQuantKey && mKVQuantParameter != nullptr && mKVQuantParameter->kScale != 0.0f;
    const bool staticQuantV = mQuantValue && mKVQuantParameter != nullptr && mKVQuantParameter->vScale != 0.0f;
    const bool dynamicQuantK = mQuantKey && !staticQuantK;
    const bool dynamicQuantV = mQuantValue && !staticQuantV;
    std::vector<std::string> qkKeys = {{"matmul_qk_div_mask", ftype, group_str}};

    std::vector<std::string> qkvKeys = {{"matmul_qkv", ftype, group_str}};
    if (mPlan.qkvSimdReduce) {
        qkvKeys.emplace_back("SIMD_GROUP_REDUCE");
    }
    std::vector<std::string> qkPrefillKeys = {{"matmul_qk_div_mask", ftype, group_str, "FOR_PREFILL"}};
    if (mHasTensorMask) {
        // Decode reads the mask too: a sliding window hides old keys even for a single query.
        if (mIsAddMask) {
            qkPrefillKeys.emplace_back("ADD_MASK");
            qkKeys.emplace_back("ADD_MASK");
        } else {
            qkPrefillKeys.emplace_back("SET_MASK");
            qkKeys.emplace_back("SET_MASK");
        }
    } else if (mKVCache && !mFacts.bidirectionalMask) {
        qkPrefillKeys.emplace_back("DEFAULT_MASK");
        if (seq_len > 1) {
            qkKeys.emplace_back("DEFAULT_MASK");
        }
    }
    if (mPlan.qkSimdMatrix) {
        qkPrefillKeys.emplace_back("SIMD_GROUP_MATRIX");
    }
    if (mPlan.causalTri) {
        qkPrefillKeys.emplace_back("CAUSAL_TRI");
    }
    std::vector<std::string> qkvPrefillKeys = {{"matmul_qkv", ftype, group_str, "FOR_PREFILL"}};
    if (mPlan.qkvSimdMatrix) {
        qkvPrefillKeys.emplace_back("SIMD_GROUP_MATRIX");
    }
    if (mPlan.causalBound) {
        // activates av_k_upper causal truncation in prefill_qkv (both non-tensor
        // and tensor variants of prefill_qkv observe CAUSAL_BOUND).
        qkvPrefillKeys.emplace_back("CAUSAL_BOUND");
    }
    if (mtbn->useFp16InsteadFp32()) {
        qkPrefillKeys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
        qkvPrefillKeys.emplace_back("MNN_METAL_FLOAT16_STORAGE");
    }
    if (mQuantKey) {
        qkKeys.emplace_back("QUANT_K");
        qkPrefillKeys.emplace_back("QUANT_K");
        if (dynamicQuantK) {
            qkKeys.emplace_back("DYNAMIC_QUANT_K");
            qkPrefillKeys.emplace_back("DYNAMIC_QUANT_K");
        }
    }
    if (mQuantValue) {
        qkvKeys.emplace_back("QUANT_V");
        qkvPrefillKeys.emplace_back("QUANT_V");
        if (dynamicQuantV) {
            qkvKeys.emplace_back("DYNAMIC_QUANT_V");
            qkvPrefillKeys.emplace_back("DYNAMIC_QUANT_V");
        }
    }
    // Reuse one-byte loads, but exclude the int8 scale/bias arithmetic.
    if (mFp8KV) {
        for (auto* k : {&qkKeys, &qkPrefillKeys}) {
            k->emplace_back("QUANT_K");
            k->emplace_back("FP8_KV");
        }
        for (auto* k : {&qkvKeys, &qkvPrefillKeys}) {
            k->emplace_back("QUANT_V");
            k->emplace_back("FP8_KV");
        }
    }
    std::vector<std::string> copyPastKeys = {{"pastkv_copy", ftype, group_str}};
    if (useVectorCopy()) {
        copyPastKeys.emplace_back("KV_COPY_VEC4");
    }
    if (mQuantValue) {
        copyPastKeys.emplace_back("KV_QUANT_V");
    }
    if (mQuantKey) {
        copyPastKeys.emplace_back("KV_QUANT_K");
    }
    if (mFp8KV) {
        copyPastKeys.emplace_back("FP8_KV");
    }
    if (dynamicQuantK || dynamicQuantV) {
        copyPastKeys.emplace_back("DYNAMIC_QUANT");
        if (mPlan.copySimdReduce) {
            copyPastKeys.emplace_back("SIMD_GROUP_REDUCE");
        }
    }
    std::vector<std::string> shaders = {"decode_qk", "decode_qkv", "prefill_qk", "prefill_qkv", "copy"};
    const bool tensorPrefillShader = mPlan.qkTensorMatrix;
    if (tensorPrefillShader) {
        shaders[2] = "prefill_qk_tensor";
        shaders[3] = "prefill_qkv_tensor";
        qkPrefillKeys.emplace_back("USE_METAL_TENSOR_OPS");
        qkvPrefillKeys.emplace_back("USE_METAL_TENSOR_OPS");
    }
    if (mOutputC4) {
        qkvKeys.emplace_back("ATTENTION_C4");
        qkvPrefillKeys.emplace_back("ATTENTION_C4");
        if (mPlan.qkvSimdReduce) {
            qkvKeys.emplace_back("ATTENTION_C4_VEC2");
            shaders[1] = "decode_qkv_c2";
        }
    }
    std::vector<std::vector<std::string>> keys = {qkKeys, qkvKeys, qkPrefillKeys, qkvPrefillKeys, copyPastKeys};
    std::vector<const char*> sources = {gMatMulDivMask(), gMatMulQKV(), gMatMulDivMask(), gMatMulQKV(), gCopyPastKV()};

    std::vector<id<MTLComputePipelineState>> pipelines(keys.size());
    for (int i = 0; i < keys.size(); ++i) {
        auto pipeline = rt->findPipeline(keys[i]);
        if (nil == pipeline && !rt->pipelineCompileFailed(keys[i])) {
            MTLCompileOptions* option = [[MTLCompileOptions alloc] init];
            auto dic = [NSMutableDictionary dictionaryWithCapacity:0];
            [dic setValue:@(keys[i][1].c_str()) forKey:@"ftype"];
            [dic setValue:@(ftype4.c_str()) forKey:@"ftype4"];
            [dic setValue:@(keys[i][2].c_str()) forKey:@"GROUP_SIZE"];
            for (int j = 3; j < keys[i].size(); ++j) {
                [dic setValue:@"1" forKey:@(keys[i][j].c_str())];
            }
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
            if (dic[@"FP8_KV"]) {
                setFp8LanguageVersion(option);
            }
#endif
            option.preprocessorMacros = dic;

            pipeline = mtbn->makeComputePipelineWithSourceOption(sources[i], shaders[i].c_str(), option,
                                                                 tensorPrefillShader && (i == 2 || i == 3));
            // Caching nil marks the compile failure so resize stops retrying.
            rt->insertPipeline(keys[i], pipeline);
        }
        const bool tensorPrefill = tensorPrefillShader && (i == 2 || i == 3);
        if (nil == pipeline || (tensorPrefill &&
            (pipeline.maxTotalThreadsPerThreadgroup < 128 ||
             pipeline.staticThreadgroupMemoryLength > context.device.maxThreadgroupMemoryLength))) {
            if (tensorPrefill) {
                MNN_PRINT("Metal Attention Tensor QK/PV unavailable; retrying non-Tensor path.\n");
                mVeto |= AttnVetoTensorApi | AttnVetoFaTc;
                _resolveRoute(inputs, mFacts.kvLen);
                return compilePipelines(inputs);
            }
            MNN_ERROR("Metal Attention required pipeline unavailable: %s.\n", shaders[i].c_str());
            return NOT_SUPPORT;
        }
        pipelines[i] = pipeline;
    }
    mKernel_qk = pipelines[0];
    mKernel_qkv = pipelines[1];
    mKernelPrefill_qk = pipelines[2];
    mKernelPrefill_qkv = pipelines[3];
    mKernel_copy = pipelines[4];

    MTLCompileOptions* option = [[MTLCompileOptions alloc] init];
    auto dic = [NSMutableDictionary dictionaryWithCapacity:0];
    [dic setValue:@(ftype.c_str()) forKey:@"ftype"];
    [dic setValue:@(ftype4.c_str()) forKey:@"ftype4"];
    if (mPlan.causalBound) {
        // bounded softmax: reduce/write only the causally-valid row prefix
        [dic setValue:@"1" forKey:@"CAUSAL_BOUND"];
    }
    if (mHasSinks) {
        [dic setValue:@"1" forKey:@"ATTENTION_SINKS"];
    }
    option.preprocessorMacros = dic;
    {
        std::vector<std::string> keys = {"softmax_sg_reduce", ftype};
        keys.emplace_back(mFacts.deviceSupportsSimdReduce ? "softmax_plane_sg" : "softmax_plane");
        if (mPlan.causalBound) {
            keys.emplace_back("CAUSAL_BOUND");
        }
        if (mHasSinks) {
            keys.emplace_back("ATTENTION_SINKS");
        }
        auto pipeline = rt->findPipeline(keys);
        if (nil == pipeline) {
            pipeline = mtbn->makeComputePipelineWithSourceOption(
                gSoftmaxSgReduce(), mFacts.deviceSupportsSimdReduce ? "softmax_plane_sg" : "softmax_plane", option);
            rt->insertPipeline(keys, pipeline);
        }
        mKernel_softmax = pipeline;
        if (nil == pipeline) return NOT_SUPPORT;
    }
    const bool fusedQkSoftmax = mPlan.route == AttnRoute::DecodeFusedQkSoftmax;
    if (fusedQkSoftmax) {
        std::string head_dim_str = std::to_string(mHeadDim);
        std::vector<std::string> keys = {"decode_qk_softmax", ftype, group_str, "HEAD_DIM_" + head_dim_str};
        // qkQsplit flips per token, so each variant needs its own pipeline.
        if (mPlan.qkQsplit) {
            keys.emplace_back("QK_QSPLIT");
        }
        if (mFacts.kvLen <= 128) {
            keys.emplace_back("SHORT_KV_128");
        }
        if (mQuantKey) {
            keys.emplace_back("QUANT_K");
            if (dynamicQuantK) {
                keys.emplace_back("DYNAMIC_QUANT_K");
            }
        }
        if (mFp8KV) {
            keys.emplace_back("QUANT_K");
            keys.emplace_back("FP8_KV");
        }
        auto pipeline = rt->findPipeline(keys);
        if (nil == pipeline) {
            MTLCompileOptions* option = [[MTLCompileOptions alloc] init];
            auto dic = [NSMutableDictionary dictionaryWithCapacity:0];
            [dic setValue:@(ftype.c_str()) forKey:@"ftype"];
            [dic setValue:@(ftype4.c_str()) forKey:@"ftype4"];
            [dic setValue:@(group_str.c_str()) forKey:@"GROUP_SIZE"];
            [dic setValue:@(head_dim_str.c_str()) forKey:@"HEAD_DIM"];
            for (int j = 4; j < keys.size(); ++j) {
                [dic setValue:@"1" forKey:@(keys[j].c_str())];
            }
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
            if (dic[@"FP8_KV"]) {
                setFp8LanguageVersion(option);
            }
#endif
            option.preprocessorMacros = dic;
            pipeline = mtbn->makeComputePipelineWithSourceOption(gDecodeQkSoftmax(), "decode_qk_softmax", option);
            rt->insertPipeline(keys, pipeline);
        }
        mKernel_qk_softmax = pipeline;
        if (nil == mKernel_qk_softmax) return NOT_SUPPORT;
    }
    if (mPlan.route == AttnRoute::DecodeSdpa) {
        std::string head_dim_str = std::to_string(mHeadDim);
        auto buildSdpa = [&](int nsg, int kvb) -> id<MTLComputePipelineState> {
            std::vector<std::string> keys = {"decode_splitkv_sdpa", ftype, group_str,
                                             "HEAD_DIM_" + head_dim_str, "NSG_" + std::to_string(nsg)};
            if (mPlan.sdpaQHeadsPerTg > 1) {
                keys.emplace_back("QHTG_" + std::to_string(mPlan.sdpaQHeadsPerTg));
            }
            if (kvb > 1) {
                keys.emplace_back("KVB_" + std::to_string(kvb));
            }
            if (mOutputC4) {
                keys.emplace_back("ATTENTION_C4");
            }
            if (mQuantKey) {
                keys.emplace_back("QUANT_K");
                if (dynamicQuantK) {
                    keys.emplace_back("DYNAMIC_QUANT_K");
                }
            }
            if (mQuantValue) {
                keys.emplace_back("QUANT_V");
                if (dynamicQuantV) {
                    keys.emplace_back("DYNAMIC_QUANT_V");
                }
            }
            if (mFp8KV) {
                keys.emplace_back("QUANT_K");
                keys.emplace_back("QUANT_V");
                keys.emplace_back("FP8_KV");
            }
            auto pipeline = rt->findPipeline(keys);
            if (nil == pipeline && !rt->pipelineCompileFailed(keys)) {
                MTLCompileOptions* option = [[MTLCompileOptions alloc] init];
                auto dic = [NSMutableDictionary dictionaryWithCapacity:0];
                [dic setValue:@(ftype.c_str()) forKey:@"ftype"];
                [dic setValue:@(ftype4.c_str()) forKey:@"ftype4"];
                [dic setValue:@(group_str.c_str()) forKey:@"GROUP_SIZE"];
                [dic setValue:@(head_dim_str.c_str()) forKey:@"HEAD_DIM"];
                [dic setValue:@(std::to_string(nsg).c_str()) forKey:@"SPLITKV_NSG"];
                // keys[0..4] plus the optional QHTG/KVB entries are structural
                // (they map to valued macros, not flags); the rest are plain
                // =1 flags.
                size_t flagStart = 5;
                if (mPlan.sdpaQHeadsPerTg > 1) {
                    [dic setValue:@(std::to_string(mPlan.sdpaQHeadsPerTg).c_str()) forKey:@"SDPA_QHEADS_PER_TG"];
                    flagStart = 6;
                }
                if (kvb > 1) {
                    [dic setValue:@(std::to_string(kvb).c_str()) forKey:@"SDPA_KV_TOKENS_PER_ITER"];
                    flagStart += 1;
                }
                for (size_t j = flagStart; j < keys.size(); ++j) {
                    [dic setValue:@"1" forKey:@(keys[j].c_str())];
                }
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
                if (dic[@"FP8_KV"]) {
                    setFp8LanguageVersion(option);
                }
#endif
                option.preprocessorMacros = dic;
                pipeline = mtbn->makeComputePipelineWithSourceOption(gDecodeSplitKV(), "decode_splitkv", option, true);
                rt->insertPipeline(keys, pipeline);
            }
            return pipeline;
        };
        // Degrade NSG until the compiled pipeline can actually host 32*NSG threads.
        int nsg = mPlan.sdpaNsg;
        id<MTLComputePipelineState> pipeline = nil;
        while (nsg >= 4) {
            pipeline = buildSdpa(nsg, mPlan.sdpaKvTokensPerIter);
            if (nil != pipeline && (int)pipeline.maxTotalThreadsPerThreadgroup >= 32 * nsg &&
                pipeline.staticThreadgroupMemoryLength <= context.device.maxThreadgroupMemoryLength) {
                break;
            }
            if (nil != pipeline) {
                MNN_PRINT("MNN::Metal SDPA: NSG %d exceeds pipeline thread cap %d, degrading\n",
                          nsg, (int)pipeline.maxTotalThreadsPerThreadgroup);
            }
            pipeline = nil;
            nsg /= 2;
        }
        if (nil == pipeline) {
            MNN_ERROR("MNN::Metal SDPA: no viable NSG, falling back to legacy decode path\n");
            mVeto |= AttnVetoSdpa;
            _resolveRoute(inputs, mFacts.kvLen);
            return compilePipelines(inputs);
        } else {
            mPlan.sdpaNsg = nsg;
            mKernel_sdpa = pipeline;
        }
        if (mFacts.kvLen >= kSdpaTwoPassMinKv) {
            std::vector<std::string> pkeys = {"decode_splitkv_partial", ftype, group_str,
                                              "HEAD_DIM_" + head_dim_str, "NSG_" + std::to_string(mPlan.sdpaNsg)};
            if (mPlan.sdpaQHeadsPerTg > 1) pkeys.emplace_back("QHTG_" + std::to_string(mPlan.sdpaQHeadsPerTg));
            if (mPlan.sdpaKvTokensPerIter > 1) pkeys.emplace_back("KVB_" + std::to_string(mPlan.sdpaKvTokensPerIter));
            if (mQuantKey) { pkeys.emplace_back("QUANT_K"); if (dynamicQuantK) pkeys.emplace_back("DYNAMIC_QUANT_K"); }
            if (mQuantValue) { pkeys.emplace_back("QUANT_V"); if (dynamicQuantV) pkeys.emplace_back("DYNAMIC_QUANT_V"); }
            if (mFp8KV) {
                pkeys.emplace_back("QUANT_K");
                pkeys.emplace_back("QUANT_V");
                pkeys.emplace_back("FP8_KV");
            }
            auto ppipeline = rt->findPipeline(pkeys);
            if (nil == ppipeline && !rt->pipelineCompileFailed(pkeys)) {
                MTLCompileOptions* option = [[MTLCompileOptions alloc] init];
                auto dic = [NSMutableDictionary dictionaryWithCapacity:0];
                [dic setValue:@(ftype.c_str()) forKey:@"ftype"];
                [dic setValue:@(ftype4.c_str()) forKey:@"ftype4"];
                [dic setValue:@(group_str.c_str()) forKey:@"GROUP_SIZE"];
                [dic setValue:@(head_dim_str.c_str()) forKey:@"HEAD_DIM"];
                [dic setValue:@(std::to_string(mPlan.sdpaNsg).c_str()) forKey:@"SPLITKV_NSG"];
                [dic setValue:@(std::to_string(mPlan.sdpaQHeadsPerTg).c_str()) forKey:@"SDPA_QHEADS_PER_TG"];
                [dic setValue:@(std::to_string(mPlan.sdpaKvTokensPerIter).c_str()) forKey:@"SDPA_KV_TOKENS_PER_ITER"];
                [dic setValue:@(std::to_string(kSdpaKvBlock).c_str()) forKey:@"SPLITKV_BLK"];
                [dic setValue:@"1" forKey:@"SPLITKV_PARTIAL"];
                if (mQuantKey) { [dic setValue:@"1" forKey:@"QUANT_K"]; if (dynamicQuantK) [dic setValue:@"1" forKey:@"DYNAMIC_QUANT_K"]; }
                if (mQuantValue) { [dic setValue:@"1" forKey:@"QUANT_V"]; if (dynamicQuantV) [dic setValue:@"1" forKey:@"DYNAMIC_QUANT_V"]; }
                if (mFp8KV) {
                    [dic setValue:@"1" forKey:@"QUANT_K"];
                    [dic setValue:@"1" forKey:@"QUANT_V"];
                    [dic setValue:@"1" forKey:@"FP8_KV"];
                }
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
                if (dic[@"FP8_KV"]) {
                    setFp8LanguageVersion(option);
                }
#endif
                option.preprocessorMacros = dic;
                ppipeline = mtbn->makeComputePipelineWithSourceOption(gDecodeSplitKV(), "decode_splitkv", option, true);
                rt->insertPipeline(pkeys, ppipeline);
            }
            std::vector<std::string> rkeys = {"decode_splitkv_reduce", ftype, group_str, "HEAD_DIM_" + head_dim_str};
            if (mOutputC4) rkeys.emplace_back("ATTENTION_C4");
            auto rpipeline = rt->findPipeline(rkeys);
            if (nil == rpipeline && !rt->pipelineCompileFailed(rkeys)) {
                MTLCompileOptions* option = [[MTLCompileOptions alloc] init];
                auto dic = [NSMutableDictionary dictionaryWithCapacity:0];
                [dic setValue:@(ftype.c_str()) forKey:@"ftype"];
                [dic setValue:@(ftype4.c_str()) forKey:@"ftype4"];
                [dic setValue:@(group_str.c_str()) forKey:@"GROUP_SIZE"];
                [dic setValue:@(head_dim_str.c_str()) forKey:@"HEAD_DIM"];
                if (mOutputC4) [dic setValue:@"1" forKey:@"ATTENTION_C4"];
                option.preprocessorMacros = dic;
                rpipeline = mtbn->makeComputePipelineWithSourceOption(gDecodeSplitKV(), "decode_splitkv_reduce", option, true);
                rt->insertPipeline(rkeys, rpipeline);
            }
            const bool partialOk = nil != ppipeline &&
                (int)ppipeline.maxTotalThreadsPerThreadgroup >= 32 * mPlan.sdpaNsg &&
                ppipeline.staticThreadgroupMemoryLength <= context.device.maxThreadgroupMemoryLength;
            if (partialOk && nil != rpipeline) {
                mPlan.sdpaTwoPass = true;
                mKernelSdpaPartial = ppipeline;
                mKernelSdpaReduce = rpipeline;
            }
        }
    }
    if (mPlan.route == AttnRoute::PrefillFaTc) {
        std::string head_dim_str = std::to_string(mHeadDim);
        // Wider PV tiles reduce matmul calls without increasing total O capacity.
        const int faTcPvN = mFp8KV && mHeadDim <= 128 ? 64 : 32;
        const std::string pv_n_str = std::to_string(faTcPvN);
        std::vector<std::string> keys = {"prefill_flash_attn_tc", ftype, "HEAD_DIM_" + head_dim_str};
        if (faTcPvN != 32) {
            keys.emplace_back("FATC_PV_N_" + pv_n_str);
        }
        if (mFp8KV) {
            keys.emplace_back("FP8_KV");
        }
        const bool preGen17CoopLayout = rt->gpuInfo().gen >= 13 && rt->gpuInfo().gen < 17;
        if (preGen17CoopLayout) {
            keys.emplace_back("MNN_METAL_COOP_PRE_G17");
        }
        if (mHasTensorMask) {
            keys.emplace_back("HAS_MASK");
        }
        if (mOutputC4) {
            keys.emplace_back("ATTENTION_C4");
        }
        const bool dynScale = mKVCache && mKVStorage->useDynamicScaleBuffer();
        const bool useKvDevTensor = !mQuantKey && !mQuantValue;
        bool fullQk = false;
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY)
        // The FP8 output offer requires a complete D128 slice and floating-point KV.
        fullQk = !mFp8Output.expired() && useKvDevTensor && mHeadDim == 128 * mPlan.faTcHeadDimNsg;
#endif
        // FP8 KV QK consumes the staged e4m3 tensor in one wide matmul2d, so
        // the q_reg / wide-K QK spellings do not apply.
        if (!mFp8KV) {
            keys.emplace_back("FATC_Q_REG");
            keys.emplace_back(fullQk ? "FATC_QK_K128" : "FATC_QK_K32");
            keys.emplace_back("FATC_Q_CT");
        }
        keys.emplace_back("FATC_O_CT");
        if (useKvDevTensor) {
            // K/V read in place as matmul2d tensor handles.
            keys.emplace_back("FATC_KV_DEV_TENSOR");
        }
        keys.emplace_back("FATC_QREV");
        const bool faTcKv64 = mPlan.faTcKv64;
        if (faTcKv64) {
            keys.emplace_back("FATC_KV_64");
            keys.emplace_back("FATC_PV_K64");
        } else {
            keys.emplace_back("FATC_PV_K32");
        }
        if (mQuantKey) {
            keys.emplace_back("QUANT_K");
            if (dynScale) {
                keys.emplace_back("DYNAMIC_QUANT_K");
            }
        }
        if (mQuantValue) {
            keys.emplace_back("QUANT_V");
            if (dynScale) {
                keys.emplace_back("DYNAMIC_QUANT_V");
            }
        }
        // Must match the dispatch threadgroup width (32 * faTcQueryNsg * faTcHeadDimNsg).
        const int faTcQueryNsg = mPlan.faTcQueryNsg;
        const int faTcHeadDimNsg = mPlan.faTcHeadDimNsg;
        std::string wm_str = std::to_string(faTcQueryNsg);
        std::string wn_str = std::to_string(faTcHeadDimNsg);
        if (faTcQueryNsg != 4) {
            keys.emplace_back("FATC_QUERY_NSG_" + wm_str);
        }
        if (faTcHeadDimNsg > 1) {
            keys.emplace_back("FATC_HEADDIM_NSG_" + wn_str);
        }
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY)
        mCanPackOutput = fullQk && !mFp8KV && !mFp8Output.expired() && faTcHeadDimNsg == 1 &&
                         mSeqLen % (16 * faTcQueryNsg) == 0;
        if (mCanPackOutput) {
            keys.emplace_back("FATC_FP8_OUTPUT");
        }
#endif
        auto pipeline = rt->findPipeline(keys);
        if (nil == pipeline && !rt->pipelineCompileFailed(keys)) {
            MTLCompileOptions* option = [[MTLCompileOptions alloc] init];
            auto dic = [NSMutableDictionary dictionaryWithCapacity:0];
            if (preGen17CoopLayout) {
                [dic setValue:@"1" forKey:@"MNN_METAL_COOP_PRE_G17"];
            }
            [dic setValue:@(ftype.c_str()) forKey:@"ftype"];
            [dic setValue:@(ftype4.c_str()) forKey:@"ftype4"];
            [dic setValue:@(head_dim_str.c_str()) forKey:@"HEAD_DIM"];
            if (mFp8KV) {
                [dic setValue:@"1" forKey:@"FP8_KV"];
            }
            if (faTcPvN != 32) {
                [dic setValue:@(pv_n_str.c_str()) forKey:@"FATC_PV_N"];
            }
            if (mHasTensorMask) {
                [dic setValue:@"1" forKey:@"HAS_MASK"];
            }
            if (mOutputC4) {
                [dic setValue:@"1" forKey:@"ATTENTION_C4"];
            }
            if (!mFp8KV) {
                [dic setValue:@"1" forKey:@"FATC_Q_REG"];
                [dic setValue:@"1" forKey:(fullQk ? @"FATC_QK_K128" : @"FATC_QK_K32")];
                [dic setValue:@"1" forKey:@"FATC_Q_CT"];
            }
            [dic setValue:@"1" forKey:@"FATC_O_CT"];
            if (useKvDevTensor) {
                [dic setValue:@"1" forKey:@"FATC_KV_DEV_TENSOR"];
            }
            [dic setValue:@"1" forKey:@"FATC_QREV"];
            if (faTcKv64) {
                [dic setValue:@"64" forKey:@"FATC_KV_SEQ_TILE_SIZE"];
                [dic setValue:@"1" forKey:@"FATC_PV_K64"];
            } else {
                [dic setValue:@"1" forKey:@"FATC_PV_K32"];
            }
            if (mQuantKey) {
                [dic setValue:@"1" forKey:@"QUANT_K"];
                if (dynScale) {
                    [dic setValue:@"1" forKey:@"DYNAMIC_QUANT_K"];
                }
            }
            if (mQuantValue) {
                [dic setValue:@"1" forKey:@"QUANT_V"];
                if (dynScale) {
                    [dic setValue:@"1" forKey:@"DYNAMIC_QUANT_V"];
                }
            }
            if (faTcQueryNsg != 4) {
                [dic setValue:@(wm_str.c_str()) forKey:@"FATC_QUERY_NSG"];
            }
            if (faTcHeadDimNsg > 1) {
                [dic setValue:@(wn_str.c_str()) forKey:@"FATC_HEADDIM_NSG"];
            }
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY)
            if (mCanPackOutput) {
                [dic setValue:@"1" forKey:@"FATC_FP8_OUTPUT"];
            }
#endif
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
            if (dic[@"FP8_KV"] || dic[@"FATC_FP8_OUTPUT"]) {
                setFp8LanguageVersion(option);
            }
#endif
            option.preprocessorMacros = dic;
            pipeline = mtbn->makeComputePipelineWithSourceOption(
                gPrefillFlashAttnTc(), "prefill_flash_attn_tc", option, true);
            rt->insertPipeline(keys, pipeline);
        }
        if (nil == pipeline || (int)pipeline.maxTotalThreadsPerThreadgroup < 32 * faTcQueryNsg * faTcHeadDimNsg ||
            pipeline.staticThreadgroupMemoryLength > context.device.maxThreadgroupMemoryLength) {
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY)
            if (mCanPackOutput) {
                if (auto output = mFp8Output.lock()) {
                    output->packed = false;
                }
                mFp8Output.reset();
                return compilePipelines(inputs);
            }
#endif
            MNN_ERROR("MNN::Metal FA-TC: pipeline unavailable (cap %d), falling back to three-stage prefill\n",
                      pipeline ? (int)pipeline.maxTotalThreadsPerThreadgroup : -1);
            // The staged fallback differs in causal optimizations and scratch requirements.
            mVeto |= AttnVetoFaTc;
            _resolveRoute(inputs, mFacts.kvLen);
            return compilePipelines(inputs);
        } else {
            mKernel_faTc = pipeline;
        }
    }
    if (mPlan.route == AttnRoute::PrefillFaSg) {
        std::string head_dim_str = std::to_string(mHeadDim);
        // The batched V loop is unrolled over head_dim fragments, so a batch width
        // that does not divide their count would index past mO.
        const int fasgVb = MetalEnv::get().fasgLoadBatch;
        const int fasgLoadBatch = (fasgVb > 0 && (mHeadDim / 8) % fasgVb == 0) ? fasgVb : 0;
        // The kernel keeps the HEAD_DIM/8 Q fragments in registers instead of
        // re-issuing them from smem on every kv tile.
        const bool dynScale = mKVCache && mKVStorage->useDynamicScaleBuffer();
        std::vector<std::string> keys = {"prefill_flash_attn_sg", ftype, "HEAD_DIM_" + head_dim_str};
        if (mPlan.faSgNsg != 8) {
            keys.emplace_back("FASG_NSG_" + std::to_string(mPlan.faSgNsg));
        }
        if (mHasTensorMask) {
            keys.emplace_back("HAS_MASK");
        }
        if (mOutputC4) {
            keys.emplace_back("ATTENTION_C4");
        }
        if (fasgLoadBatch > 0) {
            keys.emplace_back("FASG_LOADBATCH_" + std::to_string(fasgLoadBatch));
        }
        if (mQuantKey) {
            keys.emplace_back("QUANT_K");
            if (dynScale) {
                keys.emplace_back("DYNAMIC_QUANT_K");
            }
        }
        if (mQuantValue) {
            keys.emplace_back("QUANT_V");
            if (dynScale) {
                keys.emplace_back("DYNAMIC_QUANT_V");
            }
        }
        auto pipeline = rt->findPipeline(keys);
        if (nil == pipeline && !rt->pipelineCompileFailed(keys)) {
            MTLCompileOptions* option = [[MTLCompileOptions alloc] init];
            auto dic = [NSMutableDictionary dictionaryWithCapacity:0];
            [dic setValue:@(ftype.c_str()) forKey:@"ftype"];
            [dic setValue:@(ftype4.c_str()) forKey:@"ftype4"];
            [dic setValue:@(head_dim_str.c_str()) forKey:@"HEAD_DIM"];
            if (mPlan.faSgNsg != 8) {
                [dic setValue:@(std::to_string(mPlan.faSgNsg).c_str()) forKey:@"FASG_NSG"];
            }
            if (mHasTensorMask) {
                [dic setValue:@"1" forKey:@"HAS_MASK"];
            }
            if (mOutputC4) {
                [dic setValue:@"1" forKey:@"ATTENTION_C4"];
            }
            if (fasgLoadBatch > 0) {
                [dic setValue:@"1" forKey:@"FASG_LOADBATCH"];
                [dic setValue:@(std::to_string(fasgLoadBatch).c_str()) forKey:@"FASG_VB"];
            }
            if (mQuantKey) {
                [dic setValue:@"1" forKey:@"QUANT_K"];
                if (dynScale) {
                    [dic setValue:@"1" forKey:@"DYNAMIC_QUANT_K"];
                }
            }
            if (mQuantValue) {
                [dic setValue:@"1" forKey:@"QUANT_V"];
                if (dynScale) {
                    [dic setValue:@"1" forKey:@"DYNAMIC_QUANT_V"];
                }
            }
            option.preprocessorMacros = dic;
            pipeline = mtbn->makeComputePipelineWithSourceOption(
                gPrefillFlashAttnSg(), "prefill_flash_attn_sg", option, true);
            rt->insertPipeline(keys, pipeline);
        }
        if (nil == pipeline || (int)pipeline.maxTotalThreadsPerThreadgroup < 32 * mPlan.faSgNsg ||
            pipeline.staticThreadgroupMemoryLength > context.device.maxThreadgroupMemoryLength) {
            MNN_ERROR("MNN::Metal FA-SG: pipeline unavailable (cap %d), falling back to three-stage prefill\n",
                      pipeline ? (int)pipeline.maxTotalThreadsPerThreadgroup : -1);
            mVeto |= AttnVetoFaSg;
            _resolveRoute(inputs, mFacts.kvLen);
            return compilePipelines(inputs);
        }
        mKernel_faSg = pipeline;
    }
    if (fusedQkSoftmax && nil == mKernel_qk_softmax) return NOT_SUPPORT;
    return NO_ERROR;
}

int AttentionBufExecution::_resolveQseqSplit(const AttnFacts& f, AttnRoute route) const {
    if (route != AttnRoute::PrefillStaged || f.seqLen <= 32) {
        return 1;
    }
    // Both scratch tensors are live per q row: 2 * B * H * aligned_kv elements.
    const int elemBytes = f.useFp16 ? 2 : 4;
    const int scratchKvLen = ROUND_UP(f.kvLen, MetalKVCache::kAlignment);
    const int64_t bytesPerQRow = (int64_t)2 * f.batch * f.numHead * scratchKvLen * elemBytes;
    int split = 1;
    if (bytesPerQRow > 0) {
        const int64_t budget = (int64_t)MetalEnv::get().attnQSplitMB << 20;
        const int64_t maxRows = budget / bytesPerQRow;
        if (maxRows < f.seqLen) {
            split = UP_DIV(f.seqLen, (int)ALIMAX((int64_t)1, maxRows));
        }
    }
    // Round up to a power of two: the replay signature stores log2(split), and
    // equal-sized pieces keep the CAUSAL_TRI trapezoid counts uniform.
    int pow2 = 1;
    while (pow2 < split) {
        pow2 <<= 1;
    }
    // Each piece keeps a full 32-row QK tile; log2 must fit the 4-bit signature field.
    const int maxSplit = ALIMIN(f.seqLen / 32, 1 << 15);
    return ALIMAX(1, ALIMIN(pow2, maxSplit));
}

int AttentionBufExecution::_pastKvLength() const {
    return static_cast<int>(mKVStorage->lastWriteOffset());
}

AttentionBufExecution::AttnFacts AttentionBufExecution::_collectFacts(const std::vector<Tensor*>& inputs,
                                                                     int totalKv) const {
    auto mtbn = static_cast<MetalBackend*>(backend());
    auto rt = (MetalRuntime*)mtbn->runtime();
    const MetalGpuInfo& gpu = rt->gpuInfo();
    AttnFacts f;
    f.seqLen = mSeqLen;
    f.kvLen = totalKv;
    f.kvMaxLen = mKvMaxLen;
    f.decode = mSeqLen < 16;
    f.deviceSupportsSimdReduce = rt->supportSimdGroupReduce();
    f.deviceSupportsSimdMatrix = rt->supportSimdGroupMatrix();
    f.deviceSupportsTensorApi = mtbn->isSupportTensorApi();
    f.useFp16 = mtbn->useFp16InsteadFp32();
    f.gpuGen = gpu.gen;
    f.highBandwidth = gpu.tier >= MetalGpuInfo::TierPro;
    f.kvCache = mKVCache;
    f.kvInDisk = mKvInDisk;
    f.quantKey = mQuantKey;
    f.quantValue = mQuantValue;
    f.dynamicScaleBuffer = mKVStorage->useDynamicScaleBuffer();
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    f.fp8KV = mFp8KV;
#endif
    f.sinks = mHasSinks;
    // Shape only: the h2d blit is still queued, so mask bytes may be stale at encode time.
    const bool hasMask = inputs.size() > 3;
    const int maskDims = hasMask ? inputs[3]->dimensions() : 0;
    f.bidirectionalMask = IsAttentionMaskBidirectionalSentinel(
        hasMask, maskDims, hasMask ? inputs[3]->elementSize() : 0);
    // Same predicate as CPUAttention: the sentinel only candidates causality, kv_cache licenses it.
    f.causal = IsAttentionMaskCausal(hasMask, maskDims, mKVCache);
    f.trivialDecodeMask = mHasTensorMask && mIsAddMask && mSeqLen == 1 &&
                          hasMask && inputs[3]->elementSize() == 1;
    f.batch = mBatch;
    f.numHead = mNumHead;
    f.kvNumHead = mKvNumHead;
    f.headDim = mHeadDim;
    f.groupSize = mKvNumHead > 0 ? mNumHead / mKvNumHead : 1;
    // GQA kernels recover the kv head as h / param.group, so the split must be even.
    f.groupDivides = mKvNumHead > 0 && f.groupSize * mKvNumHead == mNumHead;
    return f;
}

bool AttentionBufExecution::_resolveSdpa(const AttnFacts& f, uint8_t veto, AttnPlan& p) {
    const int kvMul = (f.kvLen >= kSdpaTwoPassMinKv) ? 4 : 1;
    const int maxQh = (f.headDim >= 256) ? 2 : f.groupSize;
    p.sdpaQHeadsPerTg = 1;
    for (int cand = 2; cand <= ALIMIN(f.groupSize, maxQh); cand *= 2) {
        if (f.groupSize % cand != 0 || f.numHead % cand != 0) {
            continue;
        }
        const int threadgroups = kvMul * (f.batch * f.numHead / cand);
        if (threadgroups < 8) {
            break;
        }
        if (threadgroups < 16 && f.groupSize / cand < 2) {
            break;
        }
        p.sdpaQHeadsPerTg = cand;
    }
    if (f.groupSize % p.sdpaQHeadsPerTg != 0 || f.numHead % p.sdpaQHeadsPerTg != 0) {
        p.sdpaQHeadsPerTg = 1;
    }
    // nsg widens each threadgroup to hold tgCount*nsg constant, so qh must be resolved first.
    const int tgCount = ALIMAX(kvMul * (f.batch * f.numHead / p.sdpaQHeadsPerTg), 1);
    if (f.gpuGen >= 17) {
        // The tgCount*nsg rule does not hold on this generation.
        p.sdpaNsg = (f.kvLen >= kSdpaTwoPassMinKv && p.sdpaQHeadsPerTg * f.headDim >= 512) ? 16 : 32;
    } else {
        const int product = f.highBandwidth ? 512 : 256;
        // NSG must divide SIMD_GROUP_WIDTH: the decode_splitkv reduce visits
        // lanes lp = sgitg + rep * NSG.
        const int nsgWant = ALIMIN(ALIMAX(product / tgCount, 4), 32);
        p.sdpaNsg = 4;
        while (p.sdpaNsg * 2 <= nsgWant) {
            p.sdpaNsg *= 2;
        }
        if (f.kvLen >= kSdpaTwoPassMinKv && p.sdpaQHeadsPerTg * f.headDim >= 512) {
            // Keep two-pass split-KV at <=16 SGs/TG when per-thread O/Q state is wide
            // so each SG amortizes the cross-SG epilogue over >=32 tokens without spilling.
            p.sdpaNsg = ALIMIN(p.sdpaNsg, 16);
        }
        const bool shortKvNeedsNarrow =
            (!f.highBandwidth && f.kvLen < 512 && tgCount < 16) ||
            (f.highBandwidth && f.kvLen < 256 && tgCount < 16 &&
             p.sdpaQHeadsPerTg * f.headDim > 256);
        if (shortKvNeedsNarrow) {
            p.sdpaNsg = ALIMIN(p.sdpaNsg, 16);
        }
    }
    // threadgroup floats: s_out[NSG*32] + s_sm[NSG*qh*2]
    const int tgBytes = (p.sdpaNsg * 32 + p.sdpaNsg * p.sdpaQHeadsPerTg * 2) * (int)sizeof(float);
    const bool canUseDecodeSdpa = !(veto & AttnVetoSdpa) && !f.sinks && f.kvCache && !f.kvInDisk &&
                                  f.seqLen == 1 && f.kvLen >= kSdpaMinKv &&
                                  (f.causal || f.trivialDecodeMask) && (f.headDim % 32) == 0 &&
                                  tgBytes <= 30 * 1024;
    // KVB overlaps adjacent kv tokens' dependency chains; it only pays when TGs cannot hide them.
    const int kvbEnv = MetalEnv::get().decodeSdpaKvb;
    const bool wideKvbAuto = (f.gpuGen >= 18) || (f.gpuGen >= 16 && f.highBandwidth);
    const int kvbMinKv = wideKvbAuto ? 512 : 2048;
    const int kvbMaxTg = wideKvbAuto ? 17 : 16;
    int kvb = (kvbEnv > 0) ? kvbEnv : ((canUseDecodeSdpa && f.kvLen >= kvbMinKv && tgCount < kvbMaxTg) ? 2 : 1);
    // KVB scales the per-lane K/V staging arrays (2*KVB*DPT floats): register pressure clamp.
    if (kvb > 2 && f.headDim > 128) {
        kvb = 2;
    }
    p.sdpaKvTokensPerIter = kvb;
    p.sdpaKvBlocks = UP_DIV(f.kvLen, kSdpaKvBlock);
    return canUseDecodeSdpa;
}

// Set by threadgroup memory.
static int FusedQkSoftmaxMaxKv(int groupSize) {
    if (groupSize < 2) return 0;
    if (groupSize == 2) return 2048;
    if (groupSize <= 4) return 1024;
    if (groupSize <= 8) return 512;
    return 0;
}

AttentionBufExecution::AttnPlan AttentionBufExecution::_resolvePlan(const AttnFacts& f) const {
    AttnPlan p;
    const bool canUseTensorApi = f.deviceSupportsTensorApi && !(mVeto & AttnVetoTensorApi);

    p.copySimdReduce = f.kvCache && f.deviceSupportsSimdReduce && f.dynamicScaleBuffer;

    // Scores stay on-chip; kv >= q keeps the diagonal offset non-negative.
    // FP8 device tensors require a 128-byte KV row stride; odd D64 rows use the decoded-KV path.
    const bool fp8StrideAligned = !f.fp8KV || (f.batch * f.kvNumHead * f.headDim) % 128 == 0;
    const bool canUseFusedPrefill = !f.sinks && (f.useFp16 || f.fp8KV) && f.causal && !f.kvInDisk && f.kvLen >= f.seqLen;
    const bool isSupportedFaHeadDim = f.headDim == 64 || f.headDim == 128 || f.headDim == 256;
    const bool canUsePrefillFaTc = canUseTensorApi && canUseFusedPrefill && fp8StrideAligned && isSupportedFaHeadDim &&
                                   f.seqLen >= 64 && !(mVeto & AttnVetoFaTc);
    const int faSgSeqFloor = f.headDim == 256 ? 64 : (f.highBandwidth ? 512 : 1024);
    const bool canUsePrefillFaSg = !canUsePrefillFaTc && canUseFusedPrefill && f.useFp16 && !f.fp8KV &&
                                   isSupportedFaHeadDim && f.seqLen >= faSgSeqFloor && f.deviceSupportsSimdMatrix &&
                                   f.groupDivides && !(mVeto & AttnVetoFaSg);

    if (f.decode) {
        if (_resolveSdpa(f, mVeto, p)) {
            p.route = AttnRoute::DecodeSdpa;
        } else if (!f.sinks && f.kvCache && !f.kvInDisk && f.seqLen <= 8 &&
                   (f.causal || f.trivialDecodeMask) && f.headDim % 8 == 0 &&
                   f.kvLen <= FusedQkSoftmaxMaxKv(f.groupSize)) {
            p.route = AttnRoute::DecodeFusedQkSoftmax;
            p.qkQsplit = f.groupSize == 2 && f.gpuGen < 17 && f.kvLen >= 512;
        } else {
            p.route = AttnRoute::DecodeStaged;
        }
    } else if (canUsePrefillFaTc) {
        p.route = AttnRoute::PrefillFaTc;
        // Each SIMD-group computes one head-dimension slice; reduce partial QK before softmax.
        const int wn = (f.headDim == 256) ? 2 : 1;
        p.faTcHeadDimNsg = (f.headDim % (32 * wn) == 0) ? wn : 1;
        int wm = 4;
        if (p.faTcHeadDimNsg > 1 && f.seqLen <= 64) {
            wm = 1;
        } else if (p.faTcHeadDimNsg > 1 && f.seqLen <= 128) {
            wm = 2;
        } else {
            const int tg64 = UP_DIV(f.seqLen, 64) * f.batch * f.numHead;
            if (tg64 < 16) {
                wm = (tg64 * 2 < 16) ? 1 : 2;
            }
        }
        if (f.fp8KV && p.faTcHeadDimNsg > 1) {
            // Keep per-TG Q/P + s_xchg scratch within the 32KB threadgroup budget.
            wm = ALIMIN(wm, 2);
        }
        p.faTcQueryNsg = wm;
        p.faTcKv64 = f.fp8KV && p.faTcHeadDimNsg == 1 && f.kvLen >= kFp8Kv64MinLength;
    } else if (canUsePrefillFaSg) {
        p.route = AttnRoute::PrefillFaSg;
        if (f.headDim >= 256) {
            p.faSgNsg = 4;
            p.faSgSeqLenPerTg = 32;
        }
    } else {
        p.route = AttnRoute::PrefillStaged;
    }
    if (p.route == AttnRoute::DecodeStaged || p.route == AttnRoute::DecodeFusedQkSoftmax) {
        p.qkvSimdReduce = f.deviceSupportsSimdReduce && f.headDim * f.numHead < f.kvLen * 32;
    }
    if (p.isStaged()) {
        p.qkSimdMatrix = f.deviceSupportsSimdMatrix && f.seqLen >= 16 && f.headDim % 8 == 0;
        p.qkTensorMatrix = canUseTensorApi && f.seqLen >= 32 && f.headDim % 32 == 0;
        p.qkvSimdMatrix = f.deviceSupportsSimdMatrix && f.seqLen >= 16 && f.headDim % 4 == 0;
        if (p.route == AttnRoute::PrefillStaged) {
            // Fused kernels early-exit per tile themselves.
            const bool canUseCausalPrefill = f.causal && !f.kvInDisk && f.kvLen >= f.seqLen;
            p.causalTri = canUseCausalPrefill && (p.qkSimdMatrix || p.qkTensorMatrix);
            p.causalBound = canUseCausalPrefill;
        }
    }
    p.seqLenSplitCount = _resolveQseqSplit(f, p.route);
    return p;
}

void AttentionBufExecution::_resolveRoute(const std::vector<Tensor*>& inputs, int totalKv) {
    mFacts = _collectFacts(inputs, totalKv);
    mPlan = _resolvePlan(mFacts);
}

uint64_t AttentionBufExecution::pipelineSignature() const {
    uint64_t signature = _pathSignature(false);
    if (mPlan.route == AttnRoute::DecodeSdpa) {
        signature |= uint64_t(mPlan.sdpaNsg) << 32;
        signature |= uint64_t(mPlan.sdpaKvTokensPerIter) << 40;
    }
    // A vetoed SDPA falls back to routes that flip at more kv boundaries.
    if (mPlan.isDecode()) {
        const int boundaries[] = {2, 129, 256, 512, 513, kFp8Kv64MinLength, 1025, 2048, 2049};
        unsigned interval = 0;
        for (int boundary : boundaries) interval += mFacts.kvLen >= boundary;
        signature |= uint64_t(interval) << 48;
    }
    return signature;
}

ErrorCode AttentionBufExecution::preparePipelines(const std::vector<Tensor*>& inputs) {
    const int maskDims = inputs.size() > 3 ? inputs[3]->dimensions() : -1;
    const int maskElements = maskDims >= 0 ? inputs[3]->elementSize() : 0;
    const std::vector<int> shape = {mBatch, mSeqLen, mNumHead, mHeadDim, mKvNumHead, mCurrentKvLen,
                                   int(mHasTensorMask), int(mIsAddMask), maskDims, maskElements,
                                   int(mQuantKey), int(mQuantValue), int(mFp8KV), int(inputs.size() > 4),
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY)
                                   int(!mFp8Output.expired()),
#endif
                                   int(mKvInDisk)};
    if (!mPipelinePlans.empty() && mPreparedShape == shape) {
        return NO_ERROR;
    }
    mPreparedShape.clear();
    mPipelinePlans.clear();
    std::vector<int> kvLengths = {mCurrentKvLen};
    if (mKVCache) {
        // kv boundaries where routing or shader specialization flips; lengths only, no cache data.
        const int boundaries[] = {kSdpaMinKv, 129, 256, 512, 513, kFp8Kv64MinLength, 1025,
                                  kSdpaTwoPassMinKv, kSdpaTwoPassMinKv + 1, mSeqLen,
                                  int(int64_t(mHeadDim) * mNumHead / 32 + 1)};
        for (int boundary : boundaries) {
            for (int delta = -1; delta <= 0; ++delta) {
                const int kvLen = boundary + delta;
                if (kvLen >= mCurrentKvLen) kvLengths.push_back(kvLen);
            }
        }
    }
    std::sort(kvLengths.begin(), kvLengths.end());
    kvLengths.erase(std::unique(kvLengths.begin(), kvLengths.end()), kvLengths.end());
    ErrorCode code = NO_ERROR;
    for (int kvLen : kvLengths) {
        mVeto = AttnVetoNone;
        _resolveRoute(inputs, kvLen);
        // Key with the un-vetoed resolution: execution looks up that same key, then applies plan.veto.
        const uint64_t signature = pipelineSignature();
        if (mPipelinePlans.find(signature) != mPipelinePlans.end()) continue;
        mKernel_qk = mKernel_qkv = mKernel_copy = mKernel_softmax = nil;
        mKernelPrefill_qk = mKernelPrefill_qkv = mKernel_qk_softmax = nil;
        mKernel_sdpa = mKernel_faTc = mKernel_faSg = nil;
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY)
        mCanPackOutput = false;
#endif
        mKernelSdpaPartial = mKernelSdpaReduce = nil;
        code = compilePipelines(inputs);
        if (code != NO_ERROR) break;
        PipelinePlan plan;
        plan.qk = mKernel_qk;
        plan.qkv = mKernel_qkv;
        plan.copy = mKernel_copy;
        plan.softmax = mKernel_softmax;
        plan.prefillQk = mKernelPrefill_qk;
        plan.prefillQkv = mKernelPrefill_qkv;
        plan.qkSoftmax = mKernel_qk_softmax;
        plan.sdpa = mKernel_sdpa;
        plan.flashTc = mKernel_faTc;
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY)
        plan.canPackOutput = mCanPackOutput;
#endif
        plan.flashSg = mKernel_faSg;
        plan.sdpaPartial = mKernelSdpaPartial;
        plan.sdpaReduce = mKernelSdpaReduce;
        plan.veto = mVeto;
        plan.sdpaNsg = mPlan.sdpaNsg;
        plan.sdpaTwoPass = mPlan.sdpaTwoPass;
        mPipelinePlans.emplace(signature, plan);
    }
    if (code == NO_ERROR) {
        mPreparedShape = shape;
    } else {
        mPipelinePlans.clear();
    }
    return code;
}

ErrorCode AttentionBufExecution::prepareFreshCache(bool& ready) {
    ready = false;
    // Only a fresh in-memory window starts at offset zero. Append, compaction and prefix I/O stay in Attention.
    if (mKvDirOnDisk || mKVStorage->inDisk() || mFp8KV || backend()->getRuntime()->hint().attention.quantizedKVCache()) {
        return NO_ERROR;
    }
    if (auto* sequence = SequenceStatePolicy::fromBackend(backend())) {
        SequenceStatePolicy::Step standalone;
        const auto* history = sequence->resolveStep(standalone);
        if (!history) {
            return INPUT_DATA_ERROR;
        }
        if (!history->resetsHistory() || history->appendLen != size_t(mCurrentKvLen) ||
            sequence->loadsPrefix() || sequence->savesPrefix()) {
            return NO_ERROR;
        }
    }
    auto code = updateKVCache();
    ready = code == NO_ERROR;
    return code;
}

ErrorCode AttentionBufExecution::prepareProjectionValue(Tensor*& target) {
    auto code = prepareFreshCache(mValueInCache);
    if (mValueInCache) {
        target = mKVStorage->getValueTensor();
        if (MetalEnv::get().pipelineInfo) {
            MNN_PRINT("[Attention] projection direct V seq=%d heads=%d\n", mSeqLen, mKvNumHead);
        }
    }
    return code;
}

ErrorCode AttentionBufExecution::prepareRopeKey(Tensor*& target) {
    // In a matched QKV group the V projection precedes RoPE and has already allocated both tensors.
    mKeyInCache = mValueInCache;
    if (!mKeyInCache) {
        auto code = prepareFreshCache(mKeyInCache);
        if (!mKeyInCache) return code;
    }
    target = mKVStorage->getKeyTensor();
    if (MetalEnv::get().pipelineInfo) {
        MNN_PRINT("[Attention] RoPE direct K seq=%d heads=%d\n", mSeqLen, mKvNumHead);
    }
    return NO_ERROR;
}

ErrorCode AttentionBufExecution::updateExecutionState(const std::vector<Tensor*>& inputs) {
    auto code = mKeyInCache ? NO_ERROR : updateKVCache();
    if (code != NO_ERROR) return code;
    mVeto = AttnVetoNone;
    _resolveRoute(inputs, mKvSeqLen);
    auto iter = mPipelinePlans.find(pipelineSignature());
    if (iter == mPipelinePlans.end()) {
        // A prefix read/write flips storage mode without a shape change, so resize is skipped.
        code = preparePipelines(inputs);
        if (code != NO_ERROR) return code;
        mVeto = AttnVetoNone;
        _resolveRoute(inputs, mKvSeqLen);
        iter = mPipelinePlans.find(pipelineSignature());
    }
    if (iter == mPipelinePlans.end()) {
        MNN_ERROR("Metal Attention pipeline was not prepared by resize; execution stopped.\n");
        return NOT_SUPPORT;
    }
    const auto& plan = iter->second;
    // The route must match the plan's compiled artifacts.
    mVeto = plan.veto;
    if (plan.veto != AttnVetoNone) {
        _resolveRoute(inputs, mKvSeqLen);
    }
    // Compile outcomes, not routing inputs: both stay out of the signature.
    mPlan.sdpaNsg = plan.sdpaNsg;
    mPlan.sdpaTwoPass = plan.sdpaTwoPass;
    mKernel_qk = plan.qk;
    mKernel_qkv = plan.qkv;
    mKernel_copy = plan.copy;
    mKernel_softmax = plan.softmax;
    mKernelPrefill_qk = plan.prefillQk;
    mKernelPrefill_qkv = plan.prefillQkv;
    mKernel_qk_softmax = plan.qkSoftmax;
    mKernel_sdpa = plan.sdpa;
    mKernelSdpaPartial = plan.sdpaPartial;
    mKernelSdpaReduce = plan.sdpaReduce;
    mKernel_faTc = plan.flashTc;
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY)
    if (auto output = mFp8Output.lock()) {
        output->packed = output->claimed && plan.canPackOutput && mPlan.route == AttnRoute::PrefillFaTc &&
                         !mKvInDisk && mPlan.seqLenSplitCount == 1;
        if (output->packed && MetalEnv::get().pipelineInfo) {
            MNN_PRINT("[Attention] FP8 projection input seq=%d heads=%d\n", mSeqLen, mNumHead);
        }
    }
#endif
    mKernel_faSg = plan.flashSg;
    return handleKVAllocMemory();
}

ErrorCode AttentionBufExecution::updateKVCache() {
    if (!mKVCache) {
        mKvSeqLen = mCurrentKvLen;
        mKvMaxLen = ROUND_UP(mKvSeqLen, MetalKVCache::kAlignment);
        return NO_ERROR;
    }
    if (!mIsKVShared) {
        SequenceStatePolicy::Step standalone;
        auto* sequence = SequenceStatePolicy::fromBackend(backend());
        const auto* history = sequence ? sequence->resolveStep(standalone) : &standalone;
        if (!history) {
            return INPUT_DATA_ERROR;
        }
        if (history->resetsHistory()) {
            // Settle mode and K/V widths before alloc so cache bytes, pipelines and bindings agree.
            auto code = _resolveKvFormat();
            if (code != NO_ERROR) {
                return code;
            }
        }
        const size_t rows = static_cast<size_t>(std::max(0, mCurrentKvLen));
        auto code = mKVStorage->prepare(KVStepRequest(backend(), sequence, rows, rows));
        if (NO_ERROR != code) {
            if (OUT_OF_MEMORY == code) {
                static_cast<MetalBackend*>(backend())->runtime()->markResourceAllocFailed();
            }
            return code;
        }
    }
    mKvSeqLen = _pastKvLength() + mCurrentKvLen;
    mKvMaxLen = mKVStorage->maxLength();
    // Manager state is ground truth after alloc, incl. prefix-only disk caches and shared layers.
    mKvInDisk = mKVStorage->inDisk();
    mQuantKey = mKVStorage->quantKey();
    mQuantValue = mKVStorage->quantValue();
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    mFp8KV = mKVStorage->fp8KV();
#endif
    if (mKvMaxLen < mKvSeqLen ||
        (mKvInDisk ? (nil == mKVStorage->getKeyBuffer() || nil == mKVStorage->getValueBuffer())
                   : (nullptr == mKVStorage->getKeyTensor() || nullptr == mKVStorage->getValueTensor()))) {
        MNN_ERROR("Metal Attention KV cache preparation failed.\n");
        return OUT_OF_MEMORY;
    }
    return NO_ERROR;
}

ErrorCode AttentionBufExecution::handleKVAllocMemory() {
    constexpr auto allocType = Backend::DYNAMIC_IN_EXECUTION;
    // The scratch only holds the current KV window, not the whole cache capacity.
    const int scratchKvLen = ROUND_UP(mKvSeqLen, MetalKVCache::kAlignment);
    if (!mKVCache) {
        mKvSeqLen = mCurrentKvLen;
        mKvMaxLen = ROUND_UP(mKvSeqLen, MetalKVCache::kAlignment);

        int keySize = mKvMaxLen * mBatch * mKvNumHead * mHeadDim;
        int valueSize = mBatch * mKvNumHead * mHeadDim * mKvMaxLen;
        // Only safe because this !mKVCache block runs while onReplayUpdate
        // already bails on !mKVCache (see MetalReplay.hpp). Re-creating mTempK/V
        // on an mKVCache path would dangle recorded Tensor* bindings.
        if (nullptr == mTempK || mTempK->elementSize() != keySize) {
            mTempK.reset(Tensor::createDevice<float>({keySize}));
        }
        if (nullptr == mTempV || mTempV->elementSize() != valueSize) {
            mTempV.reset(Tensor::createDevice<float>({valueSize}));
        }

        int qSeqLenPiece = UP_DIV(mSeqLen, mPlan.seqLenSplitCount);
        bool needMalloc = mTempQK->length(0) != mBatch * mNumHead;
        if (mTempQK->length(1) != qSeqLenPiece * scratchKvLen) {
            needMalloc = true;
        }
        if (needMalloc) {
            mTempQK->setLength(0, mBatch * mNumHead);
            mTempQK->setLength(1, qSeqLenPiece * scratchKvLen);
            mTempSoftMax->setLength(0, mBatch * mNumHead);
            mTempSoftMax->setLength(1, qSeqLenPiece * scratchKvLen);
        }

        const bool gotK = backend()->onAcquireBuffer(mTempK.get(), allocType);
        const bool gotV = gotK && backend()->onAcquireBuffer(mTempV.get(), allocType);
        const bool gotQK = gotV && backend()->onAcquireBuffer(mTempQK.get(), allocType);
        const bool gotSoftMax = gotQK && backend()->onAcquireBuffer(mTempSoftMax.get(), allocType);
        // Return exactly what this attempt took; a buffer that was never
        // acquired must not be handed back to the pool.
        if (gotSoftMax) {
            backend()->onReleaseBuffer(mTempSoftMax.get(), allocType);
        }
        if (gotQK) {
            backend()->onReleaseBuffer(mTempQK.get(), allocType);
        }
        if (gotV) {
            backend()->onReleaseBuffer(mTempV.get(), allocType);
        }
        if (gotK) {
            backend()->onReleaseBuffer(mTempK.get(), allocType);
        }
        if (!gotSoftMax) {
            MNN_ERROR("MNN::Metal: OUT_OF_MEMORY when execute attention metal\n");
            static_cast<MetalBackend*>(backend())->runtime()->markResourceAllocFailed();
            return OUT_OF_MEMORY;
        }
        return NO_ERROR;
    }
    // Fused prefill keeps the accumulator in threadgroup memory, so no O(B*H*seq*kv) scratch.
    if (mPlan.isFusedPrefill()) {
        return NO_ERROR;
    }

    // SDPA writes the output itself; only the two-pass variant needs its partials.
    if (mPlan.route == AttnRoute::DecodeSdpa) {
        if (mPlan.sdpaTwoPass) {
            // Byte-allocated: a float tensor would be halved by the fp16 backend, the shader writes 4B.
            const int bytes = mPlan.sdpaKvBlocks * mBatch * mNumHead * (mHeadDim + 2) * (int)sizeof(float);
            if (nullptr == mSdpaPartials || mSdpaPartials->elementSize() < bytes) {
                mSdpaPartials.reset(Tensor::createDevice<uint8_t>({bytes}));
            }
            if (!backend()->onAcquireBuffer(mSdpaPartials.get(), allocType)) {
                MNN_ERROR("MNN::Metal: OUT_OF_MEMORY for split-KV partials\n");
                static_cast<MetalBackend*>(backend())->runtime()->markResourceAllocFailed();
                return OUT_OF_MEMORY;
            }
            backend()->onReleaseBuffer(mSdpaPartials.get(), allocType);
        }
        return NO_ERROR;
    }

    int qSeqLenPiece = UP_DIV(mSeqLen, mPlan.seqLenSplitCount);
    // decode_qk_softmax writes probabilities straight into mTempSoftMax.
    const bool needQkScratch = mPlan.route != AttnRoute::DecodeFusedQkSoftmax;
    bool needMalloc = mTempSoftMax->length(0) != mBatch * mNumHead ||
                      mTempSoftMax->length(1) != qSeqLenPiece * scratchKvLen;
    if (needMalloc) {
        mTempQK->setLength(0, mBatch * mNumHead);
        mTempQK->setLength(1, qSeqLenPiece * scratchKvLen);
        mTempSoftMax->setLength(0, mBatch * mNumHead);
        mTempSoftMax->setLength(1, qSeqLenPiece * scratchKvLen);
    }

    const bool gotQK = !needQkScratch || backend()->onAcquireBuffer(mTempQK.get(), allocType);
    const bool gotSoftMax = gotQK && backend()->onAcquireBuffer(mTempSoftMax.get(), allocType);
    if (gotSoftMax) {
        backend()->onReleaseBuffer(mTempSoftMax.get(), allocType);
    }
    if (needQkScratch && gotQK) {
        backend()->onReleaseBuffer(mTempQK.get(), allocType);
    }
    if (!gotSoftMax) {
        MNN_ERROR("MNN::Metal: OUT_OF_MEMORY when execute attention metal\n");
        static_cast<MetalBackend*>(backend())->runtime()->markResourceAllocFailed();
        return OUT_OF_MEMORY;
    }
    return NO_ERROR;
}

ErrorCode AttentionBufExecution::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (!mKVStorage) {
        if (mKVCache) {
            return NOT_SUPPORT;
        }
        mKVStorage = std::make_shared<MetalKVCache>(backend());
        mKVStorage->addReplayUser(this);
    }
    mVeto = AttnVetoNone;
    // dims>=2 is a per-element tensor mask; lower ranks are sentinels resolved by _collectFacts.
    // core/AttentionCommon.hpp -- predicate must stay identical to CPUAttention.
    mHasTensorMask = inputs.size() > 3 && inputs[3]->dimensions() >= 2;
    if (mHasTensorMask) {
        mIsAddMask = (inputs[3]->getType() == halide_type_of<float>());
    }
    mHasSinks = inputs.size() > 4;
    auto query = inputs[0];
    auto key = inputs[1];
    auto value = inputs[2];
    auto mtbn = static_cast<MetalBackend*>(backend());
    auto context = (__bridge MNNMetalContext*)mtbn->context();
    auto shape = query->shape();
    mBatch = shape[0];
    mSeqLen = shape[1];
    mNumHead = shape[2];
    mHeadDim = shape[3];
    mScale = 1.0f / sqrt(mHeadDim);
    mKvNumHead = key->shape()[2];
    mCurrentKvLen = key->shape()[1];
    mRopeKey.reset();
    mKeyInCache = mValueInCache = false;
    mKvSeqLen = mCurrentKvLen;
    // Align to MetalKVCache::kAlignment, for simd/tensor matrix load
    mKvMaxLen = ROUND_UP(mKvSeqLen, MetalKVCache::kAlignment);
    auto code = _resolveKvFormat();
    if (code != NO_ERROR) {
        return code;
    }
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY)
    if (auto old = mFp8Output.lock()) {
        old->packed = false;
    }
    mFp8Output.reset();
    if (mOutputC4 && mKVCache && !mIsKVShared && !mHasTensorMask && mBatch == 1 && mHeadDim == 128 &&
        mSeqLen % 64 == 0 && !mFp8KV && !mQuantKey && !mQuantValue && mtbn->useFp16InsteadFp32() &&
        mtbn->runtime()->prefersFp8Compute()) {
        auto desc = TensorUtils::getDescribe(outputs[0]);
        if (desc->useCount == 1 && desc->usage == Tensor::InsideDescribe::NORMAL && !desc->storageRoot &&
            desc->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
            mFp8Output = mtbn->offerFp8AttentionOutput(outputs[0]);
        }
    }
#endif
    code = preparePipelines(inputs);
    if (code == NO_ERROR && mKVCache && !mIsKVShared && !mKvInDisk && !mQuantKey && !mQuantValue && !mFp8KV &&
        mBatch == 1 && mSeqLen == mCurrentKvLen && mHeadDim == 128 && !mHasTensorMask &&
        mtbn->useFp16InsteadFp32()) {
        const bool valueShape = value->dimensions() == 4 && value->length(0) == mCurrentKvLen &&
                                value->length(1) == mKvNumHead * mHeadDim &&
                                value->length(2) == 1 && value->length(3) == 1;
        mRopeKey = mtbn->takeRopeKey(query, key, valueShape ? value : nullptr, this);
    }
    return code;
}

// The manager selects the active layout when allocating or restoring a disk prefix.
ErrorCode AttentionBufExecution::_resolveKvFormat() {
    const bool inDisk = mKVCache && (mKvDirOnDisk || mKVStorage->inDisk());
    const auto& attention = backend()->getRuntime()->hint().attention;
    const bool wantFp8KV = mKVCache && attention.useFp8KVCache &&
                           static_cast<MetalBackend*>(backend())->runtime()->supportFp8Compute();
    const bool quantize = mKVCache && !wantFp8KV;
    const bool quantK = attention.keyCacheQuantMode != AttentionConfig::Quant::None;
    // Metal maps legacy TurboQuant requests to dynamic int8 for both tensors.
    const bool quantV = attention.valueCacheQuantMode != AttentionConfig::Quant::None ||
                        attention.keyCacheQuantMode == AttentionConfig::Quant::TQ3 ||
                        attention.keyCacheQuantMode == AttentionConfig::Quant::TQ4;
    const bool staticQuantK = quantize && mKVQuantParameter && mKVQuantParameter->kScale != 0.0f;
    const bool staticQuantV = quantize && mKVQuantParameter && mKVQuantParameter->vScale != 0.0f;
    const bool dynamicQuantK = quantize && !staticQuantK && quantK;
    const bool dynamicQuantV = quantize && !staticQuantV && quantV;
    const bool hasStaticQuant = staticQuantK || staticQuantV;
    if (!inDisk && hasStaticQuant && (dynamicQuantK || dynamicQuantV)) {
        MNN_ERROR("MNN::Metal Attention: mixing static and dynamic KV cache quantization is not supported.\n");
        return NOT_SUPPORT;
    }

    mKvInDisk = inDisk;
    const bool wantQuantKey = staticQuantK || dynamicQuantK;
    mQuantKey = !inDisk && wantQuantKey;
    const bool wantQuantValue = staticQuantV || dynamicQuantV;
    mQuantValue = !inDisk && wantQuantValue;
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    mFp8KV = !inDisk && wantFp8KV;
#endif
    if (mKVCache && !mIsKVShared) {
        mKVStorage->setBatch(mBatch);
        // Metadata with both KV scales unset still permits dynamic quantization.
        mKVStorage->setKVQuantParameter(hasStaticQuant ? mKVQuantParameter : nullptr);
        mKVStorage->setAttenQuantKeyValue(wantQuantKey, wantQuantValue, wantFp8KV);
        mKVStorage->onResize(mKvNumHead, mHeadDim);
    }
    return NO_ERROR;
}
uint64_t AttentionBufExecution::_pathSignature(bool forReplay) const {
    // Any field that changes kernels or dispatch must appear here, or replay runs an old kernel.
    // Non-replay bits must stay below bit 32 so pipelineSignature() can pack SDPA metadata above.
    uint64_t sig = 0;
    int bit = 0;
    auto put = [&](uint64_t value, int width) {
        sig |= (value & ((1ull << width) - 1)) << bit;
        bit += width;
    };
    put((uint64_t)mPlan.route, 3);
    put(mPlan.qkSimdMatrix, 1);
    put(mPlan.qkTensorMatrix, 1);
    put(mPlan.qkvSimdReduce, 1);
    put(mPlan.qkvSimdMatrix, 1);
    put(mFacts.deviceSupportsSimdReduce, 1);
    put(mPlan.copySimdReduce, 1);
    put(mPlan.causalTri, 1);
    put(mPlan.causalBound, 1);
    put(mHasTensorMask, 1);
    put(mIsAddMask, 1);
    // The bidirectional sentinel drops the DEFAULT_MASK shader key.
    put(mFacts.bidirectionalMask, 1);
    put(mQuantKey, 1);
    put(mQuantValue, 1);
    put(mKVCache, 1);
    put(mKvInDisk, 1);
    put(mOutputC4, 1);
    // SHORT_KV_128 is a separately compiled variant; replay must not outlive it.
    put(mPlan.route == AttnRoute::DecodeFusedQkSoftmax && mFacts.kvLen <= 128, 1);
    put(mPlan.qkQsplit, 1);
    put(mPlan.faTcHeadDimNsg > 1, 1); // FATC_HEADDIM_NSG changes the kernel and threadgroup width.
    int wmLog2 = 0;
    while ((1 << wmLog2) < mPlan.faTcQueryNsg && wmLog2 < 3) {
        wmLog2++;
    }
    put((uint64_t)wmLog2, 2); // FATC_QUERY_NSG (1/2/4) changes BQ and threadgroup width.
    // SDPA_KV_TOKENS_PER_ITER and SDPA_QHEADS_PER_TG each change both the kernel and the dispatch grid.
    put(mPlan.sdpaKvTokensPerIter > 1, 1);
    int qhLog2 = 0;
    while ((1 << qhLog2) < mPlan.sdpaQHeadsPerTg && qhLog2 < 7) {
        qhLog2++;
    }
    put((uint64_t)qhLog2, 3);
    put(mFp8KV, 1);
    put(mPlan.faTcKv64, 1);
    if (forReplay) {
        // Changes event layout and is a compile outcome: replay key only.
        put(mPlan.sdpaTwoPass, 1);
        // log2 in 4 bits: scratch bounding needs split counts past 15.
        int qsplitLog2 = 0;
        while ((1 << qsplitLog2) < mPlan.seqLenSplitCount) {
            qsplitLog2++;
        }
        put((uint64_t)qsplitLog2, 4);
    }
    return sig;
}

// KV-copy uniforms go through setBytes (encoder-owned storage) rather than a
// persistent MTLBuffer: a shared buffer rewritten at encode time can race with
// the previous forward's copy. QK/QKV/softmax uniforms share the same hazard.
AttentionCopyParam AttentionBufExecution::_makeCopyParam(const Tensor* key, const Tensor* value) const {
    AttentionCopyParam p;
    /*
     Key -> K-Cache :   [mBatch, mKvSeqLen, mKvNumHead, mHeadDim] -> [mKvMaxLen, mBatch, mKvNumHead, mHeadDim]
     Value -> V-Cache : [mBatch, mKvSeqLen, mKvNumHead, mHeadDim] -> [mKvMaxLen, mBatch, mKvNumHead, mHeadDim]
     */
    p.head_count = mKvNumHead * mHeadDim;
    p.kv_seq_len = key->shape()[1];
    p.max_kv_len = mKvMaxLen;
    int pastLength = mKVCache ? _pastKvLength() : 0;
    p.past_kv_len = pastLength;
    p.key_in_cache = mKeyInCache;
    p.batch = mBatch;
    p.value_c4 =
        TensorUtils::getDescribe(value)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ? 1 : 0;
    if (mQuantValue && mKVQuantParameter != nullptr) {
        p.v_scale = mKVQuantParameter->vScale;
    } else {
        p.v_scale = 0.0f;
    }
    if (mQuantKey && mKVQuantParameter != nullptr) {
        p.k_scale = mKVQuantParameter->kScale;
    } else {
        p.k_scale = 0.0f;
    }
    return p;
}

AttentionQKVParam AttentionBufExecution::_makeQKVParam(const std::vector<Tensor*>& inputs, int seqLenPiece) const {
    int group_size = mNumHead / mKvNumHead;
    AttentionQKVParam p;
    p.scale = mScale;
    p.head_dim = mHeadDim;
    p.key_seq_len = mKvSeqLen;
    p.head_num = mNumHead;
    p.group = group_size;
    p.query_seq_len = mSeqLen;
    p.q_seq_piece_len = seqLenPiece;
    p.max_kv_len = mKvMaxLen;
    p.batch = mBatch;
    p.kv_align_len = MetalKVCache::kAlignment;
    p.mask_batch = mHasTensorMask ? inputs[3]->length(0) : 1;
    p.mask_head_num = (mHasTensorMask && inputs[3]->dimensions() > 3) ? inputs[3]->length(1) : 1;
    // q/k are the mask's two trailing dims at any rank: [b,h,q,k] / [b,q,k] / [q,k].
    p.mask_q_len = (mHasTensorMask && inputs[3]->dimensions() > 2) ? inputs[3]->length(inputs[3]->dimensions() - 2) : 1;
    p.mask_k_len = (mHasTensorMask && inputs[3]->dimensions() > 0) ? inputs[3]->length(inputs[3]->dimensions() - 1) : 1;
    if (mQuantValue && mKVQuantParameter != nullptr) {
        p.v_scale = mKVQuantParameter->vScale;
    } else {
        p.v_scale = 0.0f;
    }
    if (mQuantKey && mKVQuantParameter != nullptr) {
        p.k_scale = mKVQuantParameter->kScale;
    } else {
        p.k_scale = 0.0f;
    }
    return p;
}
AttentionSoftmaxParam AttentionBufExecution::_makeSoftmaxParam(int seqLenPiece) const {
    // [mBatch, mNumHead, mSeqLen, mKvSeqLen]
    int inside = 1;
    int outside = mBatch * mNumHead * seqLenPiece;
    int axis = mKvSeqLen;
    int axis_align = ROUND_UP(axis, MetalKVCache::kAlignment);
    AttentionSoftmaxParam sp;
    // Inside, axis, outside, plane(invalid)
    sp.v[0] = inside;
    sp.v[1] = axis;
    sp.v[2] = outside;
    sp.v[3] = axis_align;
    // CAUSAL_BOUND fields (ignored by non-causal softmax variants). causal_base is
    // written piece-independent and the piece offset is bound per dispatch as seq_idx.
    sp.v[4] = seqLenPiece;
    sp.v[5] = (mKvSeqLen - mSeqLen) + 1;
    sp.v[6] = mNumHead;
    return sp;
}
ErrorCode AttentionBufExecution::onBeforeExecute(const std::vector<Tensor*>& inputs,
                                                 const std::vector<Tensor*>& outputs) {
    auto code = updateExecutionState(inputs);
    if (code != NO_ERROR) {
        mKeyInCache = mValueInCache = false;
    }
    return code;
}

void AttentionBufExecution::onAfterExecute(const std::vector<Tensor*>&, const std::vector<Tensor*>&, ErrorCode) {
    mKeyInCache = mValueInCache = false;
}

void AttentionBufExecution::onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                     id<MTLComputeCommandEncoder> encoder) {
    auto query = inputs[0];
    auto key = inputs[1];
    auto value = inputs[2];
    auto mtbn = static_cast<MetalBackend*>(backend());
    auto context = (__bridge MNNMetalContext*)mtbn->context();

    int group_size = mNumHead / mKvNumHead;

    Tensor* tempTensorK;
    Tensor* tempTensorV;
    id<MTLBuffer> tempBufferK;
    id<MTLBuffer> tempBufferV;
    if (mKvInDisk) {
        tempBufferK = mKVStorage->getKeyBuffer();
        tempBufferV = mKVStorage->getValueBuffer();
    } else if (mKVCache) {
        tempTensorK = mKVStorage->getKeyTensor();
        tempTensorV = mKVStorage->getValueTensor();
    } else {
        tempTensorK = mTempK.get();
        tempTensorV = mTempV.get();
    }

#if MNN_METAL_OP_PROFILE
    static_cast<MetalBackend*>(backend())->setProfileSubtag("copy");
#endif
    if (!mIsKVShared && !(mKeyInCache && mValueInCache)) {
        const AttentionCopyParam copyParam = _makeCopyParam(key, value);
        int copy_line = key->shape()[1];

        id<MTLComputePipelineState> pipeline = mKernel_copy;
        [encoder setComputePipelineState:pipeline];
        MetalBackend::setTensor(key, encoder, 0);
        MetalBackend::setTensor(value, encoder, 1);
        if (mKvInDisk) {
            MetalBackend::setBuffer(tempBufferK, 0, encoder, 2);
            MetalBackend::setBuffer(tempBufferV, 0, encoder, 3);
        } else {
            MetalBackend::setTensor(tempTensorK, encoder, 2);
            MetalBackend::setTensor(tempTensorV, encoder, 3);
        }
        [encoder setBytes:&copyParam length:sizeof(AttentionCopyParam) atIndex:4];
        if (mKVCache && mKVStorage->getKScaleBuffer() != nil) {
            [encoder setBuffer:mKVStorage->getKScaleBuffer() offset:0 atIndex:8];
            [encoder setBuffer:mKVStorage->getVScaleBuffer() offset:0 atIndex:9];
        }

        std::pair<MTLSize, MTLSize> gl;
        if (mKVCache && mKVStorage->getKScaleBuffer() != nil) {
            int localSize = mPlan.copySimdReduce ? 32 : 128;
            gl = std::make_pair(MTLSizeMake(1, copy_line, mBatch), MTLSizeMake(localSize, 1, 1));
        } else if (mPlan.route == AttnRoute::DecodeFusedQkSoftmax) {
            gl = std::make_pair(MTLSizeMake(UP_DIV(mKvNumHead * mHeadDim, 128), copy_line, mBatch), MTLSizeMake(128, 1, 1));
        } else {
            const int width = copyParam.head_count / (useVectorCopy() ? 4 : 1);
            gl = [context computeBestGroupAndLocal:pipeline threads:MTLSizeMake(width, copy_line, mBatch)];
        }

        [encoder dispatchThreadgroups:gl.first threadsPerThreadgroup:gl.second];
    }
#if MNN_METAL_OP_PROFILE
    {
        auto* mtbn = static_cast<MetalBackend*>(backend());
        const char* subtag = "qk";
        switch (mPlan.route) {
            case AttnRoute::PrefillFaTc:          subtag = "fa_tc"; break;
            case AttnRoute::DecodeSdpa:           subtag = "sdpa_fused"; break;
            case AttnRoute::DecodeFusedQkSoftmax: subtag = "qk_softmax_fused"; break;
            case AttnRoute::DecodeStaged:         subtag = "qk_short"; break;
            default: break;
        }
        encoder = mtbn->profileNextSubpass(subtag);
    }
#endif

    int seqLenPiece = UP_DIV(mSeqLen, mPlan.seqLenSplitCount);
    const AttentionQKVParam qkvParam = _makeQKVParam(inputs, seqLenPiece);

    for (int seq_idx = 0; seq_idx < mPlan.seqLenSplitCount; seq_idx++) {
        if (mPlan.route == AttnRoute::PrefillFaTc) {
            // Fused prefill on the tensor API: one dispatch, S and O in registers.
            [encoder setComputePipelineState:mKernel_faTc];
            MetalBackend::setTensor(query, encoder, 0);
            MetalBackend::setTensor(outputs[0], encoder, 1);
            MetalBackend::setTensor(tempTensorK, encoder, 2);
            MetalBackend::setTensor(tempTensorV, encoder, 3);
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY)
            // Resize compiles one pipeline before the downstream projection can claim the output.
            auto output = mFp8Output.lock();
            struct {
                AttentionQKVParam qkv;
                int packOutput;
            } tcParam = {qkvParam, output && output->packed};
            [encoder setBytes:&tcParam length:sizeof(tcParam) atIndex:4];
#else
            [encoder setBytes:&qkvParam length:sizeof(AttentionQKVParam) atIndex:4];
#endif
            [encoder setBytes:&seq_idx length:sizeof(seq_idx) atIndex:5];
            if (mHasTensorMask) {
                MetalBackend::setTensor(inputs[3], encoder, 8);
            }
            if (mKVCache && mQuantKey && mKVStorage->getKScaleBuffer() != nil) {
                [encoder setBuffer:mKVStorage->getKScaleBuffer() offset:0 atIndex:9];
            }
            if (mKVCache && mQuantValue && mKVStorage->getVScaleBuffer() != nil) {
                [encoder setBuffer:mKVStorage->getVScaleBuffer() offset:0 atIndex:10];
            }
            const int faTcBQ = mPlan.faTcQueryNsg * 16;
            [encoder dispatchThreadgroups:MTLSizeMake(UP_DIV(seqLenPiece, faTcBQ), mBatch * mNumHead, 1)
                    threadsPerThreadgroup:MTLSizeMake(32 * mPlan.faTcQueryNsg * mPlan.faTcHeadDimNsg, 1, 1)];
#if MNN_METAL_OP_PROFILE
            if (seq_idx + 1 < mPlan.seqLenSplitCount) {
                encoder = static_cast<MetalBackend*>(backend())->profileNextSubpass("fa_tc");
            }
#endif
            continue;
        }
        if (mPlan.route == AttnRoute::PrefillFaSg) {
            [encoder setComputePipelineState:mKernel_faSg];
            MetalBackend::setTensor(query, encoder, 0);
            MetalBackend::setTensor(outputs[0], encoder, 1);
            MetalBackend::setTensor(tempTensorK, encoder, 2);
            MetalBackend::setTensor(tempTensorV, encoder, 3);
            [encoder setBytes:&qkvParam length:sizeof(AttentionQKVParam) atIndex:4];
            [encoder setBytes:&seq_idx length:sizeof(seq_idx) atIndex:5];
            int fa_kv_start = 0;
            int fa_kv_len   = mKvSeqLen;
            [encoder setBytes:&fa_kv_start length:sizeof(int) atIndex:6];
            [encoder setBytes:&fa_kv_len   length:sizeof(int) atIndex:7];
            if (mHasTensorMask) {
                MetalBackend::setTensor(inputs[3], encoder, 8);
            }
            if (mKVCache && mQuantKey && mKVStorage->getKScaleBuffer() != nil) {
                [encoder setBuffer:mKVStorage->getKScaleBuffer() offset:0 atIndex:9];
            }
            if (mKVCache && mQuantValue && mKVStorage->getVScaleBuffer() != nil) {
                [encoder setBuffer:mKVStorage->getVScaleBuffer() offset:0 atIndex:10];
            }
            [encoder dispatchThreadgroups:MTLSizeMake(UP_DIV(seqLenPiece, mPlan.faSgSeqLenPerTg), mBatch * mNumHead, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, mPlan.faSgNsg, 1)];
#if MNN_METAL_OP_PROFILE
            {
                auto* mtbn2 = static_cast<MetalBackend*>(backend());
                encoder = mtbn2->profileNextSubpass("flash_attn_sg");
            }
#endif
            continue;
        }
        if (mPlan.route == AttnRoute::DecodeSdpa && mPlan.sdpaTwoPass) {
            [encoder setComputePipelineState:mKernelSdpaPartial];
            MetalBackend::setTensor(query, encoder, 0);
            MetalBackend::setTensor(outputs[0], encoder, 1);
            MetalBackend::setTensor(tempTensorK, encoder, 2);
            MetalBackend::setTensor(tempTensorV, encoder, 3);
            [encoder setBytes:&qkvParam length:sizeof(AttentionQKVParam) atIndex:4];
            MetalBackend::setTensor(mSdpaPartials.get(), encoder, 10);
            if (mQuantKey && mKVStorage->getKScaleBuffer() != nil) {
                [encoder setBuffer:mKVStorage->getKScaleBuffer() offset:0 atIndex:8];
            }
            if (mQuantValue && mKVStorage->getVScaleBuffer() != nil) {
                [encoder setBuffer:mKVStorage->getVScaleBuffer() offset:0 atIndex:9];
            }
            const int gridGroups = mBatch * (mNumHead / mPlan.sdpaQHeadsPerTg);
            [encoder dispatchThreadgroups:MTLSizeMake(mPlan.sdpaKvBlocks, gridGroups, 1)
                    threadsPerThreadgroup:MTLSizeMake(32 * mPlan.sdpaNsg, 1, 1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [encoder setComputePipelineState:mKernelSdpaReduce];
            MetalBackend::setTensor(outputs[0], encoder, 1);
            MetalBackend::setTensor(mSdpaPartials.get(), encoder, 10);
            [encoder setBytes:&qkvParam length:sizeof(AttentionQKVParam) atIndex:4];
            [encoder setBytes:&mPlan.sdpaKvBlocks length:sizeof(mPlan.sdpaKvBlocks) atIndex:11];
            [encoder dispatchThreadgroups:MTLSizeMake(mBatch * mNumHead, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            continue;
        }
        if (mPlan.route == AttnRoute::DecodeSdpa) {
            // Fused decode SDPA: one threadgroup per q-head group sweeps the
            // whole kv range and writes the final output itself -- one kernel,
            // no reduce dispatch, no partials.
            [encoder setComputePipelineState:mKernel_sdpa];
            MetalBackend::setTensor(query, encoder, 0);
            MetalBackend::setTensor(outputs[0], encoder, 1);
            MetalBackend::setTensor(tempTensorK, encoder, 2);
            MetalBackend::setTensor(tempTensorV, encoder, 3);
            [encoder setBytes:&qkvParam length:sizeof(AttentionQKVParam) atIndex:4];
            if (mQuantKey && mKVStorage->getKScaleBuffer() != nil) {
                [encoder setBuffer:mKVStorage->getKScaleBuffer() offset:0 atIndex:8];
            }
            if (mQuantValue && mKVStorage->getVScaleBuffer() != nil) {
                [encoder setBuffer:mKVStorage->getVScaleBuffer() offset:0 atIndex:9];
            }
            const int gridGroups = mBatch * (mNumHead / mPlan.sdpaQHeadsPerTg);
            [encoder dispatchThreadgroups:MTLSizeMake(1, gridGroups, 1)
                    threadsPerThreadgroup:MTLSizeMake(32 * mPlan.sdpaNsg, 1, 1)];
            // No trailing profileNextSubpass: "sdpa_fused" subtag was set after
            // the copy flush; a trailing call would add an empty encoder.
            continue;
        }
        if (mPlan.route == AttnRoute::DecodeFusedQkSoftmax) {
            [encoder setComputePipelineState:mKernel_qk_softmax];
            MetalBackend::setTensor(query, encoder, 0);
            MetalBackend::setTensor(mTempSoftMax.get(), encoder, 1);
            MetalBackend::setTensor(tempTensorK, encoder, 2);
            [encoder setBytes:&seq_idx length:sizeof(seq_idx) atIndex:3];
            [encoder setBytes:&qkvParam length:sizeof(AttentionQKVParam) atIndex:4];
            if (mKVCache && mQuantKey && mKVStorage->getKScaleBuffer() != nil) {
                [encoder setBuffer:mKVStorage->getKScaleBuffer() offset:0 atIndex:8];
            }
            int gridZ = mPlan.qkQsplit ? group_size : 1;
            int qkGroups = mBatch * (mNumHead / group_size) * seqLenPiece;
            int maxLocalSize = ALIMAX(32, ((int)mKernel_qk_softmax.maxTotalThreadsPerThreadgroup / 32) * 32);
            int localSize = qkGroups <= 8 ? ALIMIN(maxLocalSize, ALIMAX(128, ROUND_UP(mKvSeqLen, 32))) :
                            ALIMIN(maxLocalSize, ALIMAX(64, ROUND_UP(UP_DIV(mKvSeqLen, 6), 32)));
            if (mPlan.qkQsplit) {
                localSize = ALIMIN(maxLocalSize, ALIMAX(128, ROUND_UP(UP_DIV(mKvSeqLen, 2), 32)));
            }
            auto gl = std::make_pair(MTLSizeMake(mBatch * (mNumHead / group_size), seqLenPiece, gridZ), MTLSizeMake(localSize, 1, 1));
            [encoder dispatchThreadgroups:gl.first threadsPerThreadgroup:gl.second];
        } else {
            id<MTLComputePipelineState> pipeline;
            if (mPlan.isDecode()) {
                pipeline = mKernel_qk;
            } else {
                pipeline = mKernelPrefill_qk;
            }
            // Split by tile size so the trapezoid tile-count formula matches
            // the CAUSAL_TRI remap in the shader (16-tile for prefill_qk,
            // 32-tile for prefill_qk_tensor).
            const bool useSimdCausalTri   = mPlan.causalTri && mPlan.qkSimdMatrix && !mPlan.qkTensorMatrix;
            const bool useTensorCausalTri = mPlan.causalTri && mPlan.qkTensorMatrix;
            [encoder setComputePipelineState:pipeline];
            // [mBatch, mSeqLen, mNumHead, mHeadDim]
            MetalBackend::setTensor(query, encoder, 0);
            // [mBatch, mNumHead, mSeqLen, mKvSeqLen]
            MetalBackend::setTensor(mTempQK.get(), encoder, 1);
            // [mKvSeqLen, mBatch, mKvNumHead, mHeadDim]
            if (mKvInDisk) {
                MetalBackend::setBuffer(tempBufferK, 0, encoder, 2);
            } else {
                MetalBackend::setTensor(tempTensorK, encoder, 2);
            }
            [encoder setBytes:&seq_idx length:sizeof(seq_idx) atIndex:3];
            [encoder setBytes:&qkvParam length:sizeof(AttentionQKVParam) atIndex:4];
            if (mKVCache && mKVStorage->getKScaleBuffer() != nil) {
                [encoder setBuffer:mKVStorage->getKScaleBuffer() offset:0 atIndex:8];
                [encoder setBuffer:mKVStorage->getVScaleBuffer() offset:0 atIndex:9];
            }
            int kv_start = 0, current_block_len = mKvSeqLen;
            [encoder setBytes:&kv_start length:sizeof(kv_start) atIndex:5];
            [encoder setBytes:&current_block_len length:sizeof(int) atIndex:6];
            if (mHasTensorMask) {
                MetalBackend::setTensor(inputs[3], encoder, 7);
            }

            int decode_grid_y = mBatch * mNumHead;
            std::pair<MTLSize, MTLSize> gl;
            if (mPlan.isDecode()) {
                gl = [context computeBestGroupAndLocal:pipeline
                                               threads:MTLSizeMake(seqLenPiece, decode_grid_y / group_size, mKvSeqLen)];
            } else if (mPlan.qkTensorMatrix) {
                if (useTensorCausalTri) {
                    // Trapezoid tile count for 32x32 tiles — mirrors the
                    // CAUSAL_TRI remap in prefill_qk_tensor. Same closed-form
                    // as the 16-tile variant with 32 substituted for 16.
                    int qt = UP_DIV(seqLenPiece, 32);
                    int kt = UP_DIV(mKvSeqLen, 32);
                    int D = (mKvSeqLen - mSeqLen) + seq_idx * seqLenPiece; // kv_start == 0
                    int base = (D + 31) / 32 + 1;
                    int r = kt - base + 1;
                    r = r < 0 ? 0 : (r > qt ? qt : r);
                    NSUInteger total = (NSUInteger)((long)r * base + (long)r * (r - 1) / 2 + (long)(qt - r) * kt);
                    gl = std::make_pair(MTLSizeMake(total, 1, decode_grid_y), MTLSizeMake(128, 1, 1));
                } else {
                    gl = std::make_pair(MTLSizeMake(UP_DIV(seqLenPiece, 32), UP_DIV(mKvSeqLen, 32), decode_grid_y),
                                        MTLSizeMake(128, 1, 1));
                }
            } else if (mPlan.qkSimdMatrix) {
                if (useSimdCausalTri) {
                    // Trapezoid tile count — must mirror the CAUSAL_TRI remap in
                    // prefill_qk: row-tile lq covers v(lq) = min(kt, lq + base)
                    // k-tiles; rows 0..r-1 triangle, rows r..qt-1 full kt.
                    int qt = UP_DIV(seqLenPiece, 16);
                    int kt = UP_DIV(mKvSeqLen, 16);
                    int D = (mKvSeqLen - mSeqLen) + seq_idx * seqLenPiece; // kv_start == 0
                    int base = (D + 15) / 16 + 1;
                    int r = kt - base + 1;
                    r = r < 0 ? 0 : (r > qt ? qt : r);
                    NSUInteger total = (NSUInteger)((long)r * base + (long)r * (r - 1) / 2 + (long)(qt - r) * kt);
                    gl = std::make_pair(MTLSizeMake(total, 1, decode_grid_y), MTLSizeMake(32, 1, 1));
                } else {
                    gl = std::make_pair(MTLSizeMake(UP_DIV(seqLenPiece, 16), UP_DIV(mKvSeqLen, 16), decode_grid_y),
                                        MTLSizeMake(32, 1, 1));
                }
            } else {
                gl = [context computeBestGroupAndLocal:pipeline
                                               threads:MTLSizeMake(seqLenPiece, decode_grid_y, mKvSeqLen)];
            }
            [encoder dispatchThreadgroups:gl.first threadsPerThreadgroup:gl.second];
#if MNN_METAL_OP_PROFILE
            {
                auto* mtbn = static_cast<MetalBackend*>(backend());
                encoder = mtbn->profileNextSubpass("softmax");
            }
#endif
            int inside = 1;
            int outside = mBatch * mNumHead * seqLenPiece;
            const AttentionSoftmaxParam softmaxParam = _makeSoftmaxParam(seqLenPiece);
            [encoder setComputePipelineState:mKernel_softmax];
            // [mBatch, mNumHead, mSeqLen, mKvSeqLen]
            MetalBackend::setTensor(mTempQK.get(), encoder, 0);
            // [mBatch, mNumHead, mSeqLen, ROUND_UP(mKvSeqLen, MetalKVCache::kAlignment)]
            MetalBackend::setTensor(mTempSoftMax.get(), encoder, 1);
            [encoder setBytes:&softmaxParam length:sizeof(AttentionSoftmaxParam) atIndex:2];
            if (mHasSinks) {
                MetalBackend::setTensor(inputs[4], encoder, 4);
            }
            if (mPlan.causalBound) {
                // Both setBytes: each dispatch keeps its own seq_idx regardless of
                // what later pieces of the same command buffer encode.
                [encoder setBytes:&seq_idx length:sizeof(seq_idx) atIndex:3];
            }

            int thread_group_size = 32;
            std::pair<MTLSize, MTLSize> softmaxGl;
            if (mFacts.deviceSupportsSimdReduce) {
                softmaxGl = std::make_pair(MTLSizeMake(inside, outside, 1), MTLSizeMake(thread_group_size, 1, 1));
            } else {
                softmaxGl = [context computeBestGroupAndLocal:mKernel_softmax threads:MTLSizeMake(inside, outside, 1)];
            }

            [encoder dispatchThreadgroups:softmaxGl.first threadsPerThreadgroup:softmaxGl.second];
        }
#if MNN_METAL_OP_PROFILE
        {
            auto* mtbn = static_cast<MetalBackend*>(backend());
            encoder = mtbn->profileNextSubpass("av");
        }
#endif
        {
            id<MTLComputePipelineState> pipeline;
            if (mPlan.isDecode()) {
                pipeline = mKernel_qkv;
            } else {
                pipeline = mKernelPrefill_qkv;
            }
            [encoder setComputePipelineState:pipeline];
            // [mBatch, mNumHead, mSeqLen, ROUND_UP(mKvSeqLen, MetalKVCache::kAlignment)]
            MetalBackend::setTensor(mTempSoftMax.get(), encoder, 0);
            // [mBatch, mSeqLen, mNumHead, mHeadDim]
            MetalBackend::setTensor(outputs[0], encoder, 1);
            // [mBatch, mKvNumHead, mHeadDim, mMaxSeqLen]
            if (mKvInDisk) {
                MetalBackend::setBuffer(tempBufferV, 0, encoder, 2);
            } else {
                MetalBackend::setTensor(tempTensorV, encoder, 2);
            }
            [encoder setBytes:&seq_idx length:sizeof(seq_idx) atIndex:3];
            [encoder setBytes:&qkvParam length:sizeof(AttentionQKVParam) atIndex:4];
            if (mKVCache && mKVStorage->getKScaleBuffer() != nil) {
                [encoder setBuffer:mKVStorage->getKScaleBuffer() offset:0 atIndex:8];
                [encoder setBuffer:mKVStorage->getVScaleBuffer() offset:0 atIndex:9];
            }
            std::pair<MTLSize, MTLSize> gl;
            if (mPlan.qkvSimdReduce) {
                int grid_z = mOutputC4 ? UP_DIV(mHeadDim, 2) : mHeadDim;
                gl = std::make_pair(MTLSizeMake(seqLenPiece, mBatch * mNumHead, grid_z), MTLSizeMake(32, 1, 1));
            } else if (mPlan.qkTensorMatrix) {
                gl = std::make_pair(MTLSizeMake(UP_DIV(seqLenPiece, 32), UP_DIV(mHeadDim, 32), mBatch * mNumHead),
                                    MTLSizeMake(128, 1, 1));
            } else if (mPlan.qkvSimdMatrix) {
                gl = std::make_pair(MTLSizeMake(UP_DIV(seqLenPiece, 16), UP_DIV(mHeadDim, 16), mBatch * mNumHead),
                                    MTLSizeMake(32, 1, 1));
            } else {
                gl = [context computeBestGroupAndLocal:pipeline
                                               threads:MTLSizeMake(seqLenPiece, mBatch * mNumHead, mHeadDim)];
            }
            [encoder dispatchThreadgroups:gl.first threadsPerThreadgroup:gl.second];
        }
    }

    if (mKVCache && !mIsKVShared) {
        mKVStorage->commit();
    }
    // Replay bookkeeping: capture the structural fingerprint + raw scale-buffer
    // identities so onReplayUpdate can detect path switches / KV reallocations.
    mLastEncodeSig = _pathSignature(true);
    mBoundStorageGeneration = mKVStorage ? mKVStorage->storageGeneration() : 0;
    mLastKScaleBuffer = (mKVCache && mKVStorage) ? mKVStorage->getKScaleBuffer() : nil;
    mLastVScaleBuffer = (mKVCache && mKVStorage) ? mKVStorage->getVScaleBuffer() : nil;
    mLastSdpaPartials = mPlan.sdpaTwoPass ? mSdpaPartials.get() : nullptr;
    if (mKVCache && !mKvInDisk && mKVStorage) {
        mLastKTensor = mKVStorage->getKeyTensor();
        mLastVTensor = mKVStorage->getValueTensor();
    } else {
        mLastKTensor = nullptr;
        mLastVTensor = nullptr;
    }
    return;
}

bool AttentionBufExecution::onReplayUpdate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    // Replay only for in-memory KV-cache decode with a single seq piece; anything
    // else (prefill, disk KV, split, shared layers) bails and re-encodes.
    // Checks here use last-encode state; the signature below is authoritative.
    if (!mKVCache || mIsKVShared || mKvInDisk || mPlan.isFusedPrefill() || mPlan.seqLenSplitCount != 1) {
        return false;
    }
    // Reserve compaction is not idempotent across replay fallback.
    if (auto* sequence = SequenceStatePolicy::fromBackend(backend())) {
        SequenceStatePolicy::Step standalone;
        const auto* history = sequence->resolveStep(standalone);
        if (!history || history->hasCompaction()) {
            return false;
        }
    }
    // onBeforeExecute already advanced KV, even if validation below falls back to a normal encode.
    if (!mPlan.isDecode() || _pathSignature(true) != mLastEncodeSig || !mKVStorage ||
        mBoundStorageGeneration != mKVStorage->storageGeneration()) {
        return false;
    }
    // Raw scale-buffer bindings are not tensor-validated by the replay layer;
    // a KV-cache realloc swaps them, so compare identities explicitly.
    auto kScale = mKVStorage ? mKVStorage->getKScaleBuffer() : nil;
    auto vScale = mKVStorage ? mKVStorage->getVScaleBuffer() : nil;
    if (kScale != mLastKScaleBuffer || vScale != mLastVScaleBuffer) {
        return false;
    }
    // KV expansion resets mPastKey/V and dangles recorded Tensor* bindings.
    // Detect by tensor identity (buffer identity isn't reliable); pointers
    // are compared, never dereferenced.
    if (mKVStorage->getKeyTensor() != mLastKTensor ||
        mKVStorage->getValueTensor() != mLastVTensor) {
        return false;
    }
    // Check identity before validation dereferences the possibly destroyed scratch Tensor.
    const bool sdpaTwoPass = mPlan.route == AttnRoute::DecodeSdpa && mPlan.sdpaTwoPass;
    if (sdpaTwoPass && mSdpaPartials.get() != mLastSdpaPartials) {
        return false;
    }
    // Structural layout must match the recording before patching by position.
    const int expectEvents = sdpaTwoPass ? 4 :
                             (mPlan.route == AttnRoute::DecodeSdpa ? 2 :
                              (mPlan.route == AttnRoute::DecodeFusedQkSoftmax ? 3 : 4));
    if ((int)mReplayEvents.size() != expectEvents) {
        return false;
    }
    const auto selectedPipeline = sdpaTwoPass ? mKernelSdpaPartial :
                                  (mPlan.route == AttnRoute::DecodeSdpa ? mKernel_sdpa :
                                   (mPlan.route == AttnRoute::DecodeFusedQkSoftmax ? mKernel_qk_softmax : mKernel_qk));
    if (mReplayEvents[0].pipeline != mKernel_copy || mReplayEvents[1].pipeline != selectedPipeline) {
        return false;
    }
    if (sdpaTwoPass && (mReplayEvents[2].barrierScope != MTLBarrierScopeBuffers ||
                        mReplayEvents[3].pipeline != mKernelSdpaReduce)) {
        return false;
    }
    for (int i = 0; i < expectEvents; ++i) {
        const auto expectedType = sdpaTwoPass && i == 2 ? MetalReplayEvent::BarrierScope : MetalReplayEvent::Dispatch;
        if (mReplayEvents[i].type != expectedType) {
            return false;
        }
    }
    // Validate tensor bindings up front: kvLength is advanced below, and a
    // late metalReplayEmit failure would fall back to onEncode and advance it
    // a second time.
    if (!metalReplayValidate(mReplayEvents)) {
        return false;
    }

    auto mtbn = static_cast<MetalBackend*>(backend());
    auto context = (__bridge MNNMetalContext*)mtbn->context();
    int group_size = mNumHead / mKvNumHead;
    int seqLenPiece = UP_DIV(mSeqLen, mPlan.seqLenSplitCount);

    // Patch per-token state inside recorded events. The three uniform structs
    // travel as setBytes args (see _makeCopyParam) and are keyed by (index, size);
    // sizes are disjoint so matches are unambiguous.
    {
        const AttentionCopyParam copyParam = _makeCopyParam(inputs[1], inputs[2]);
        const AttentionQKVParam qkvParam = _makeQKVParam(inputs, seqLenPiece);
        const AttentionSoftmaxParam softmaxParam = _makeSoftmaxParam(seqLenPiece);
        for (auto& e : mReplayEvents) {
            for (auto& by : e.bytesArgs) {
                if (by.first == 4 && by.second.size() == sizeof(AttentionCopyParam)) {
                    memcpy(by.second.data(), &copyParam, sizeof(AttentionCopyParam));
                } else if (by.first == 4 && by.second.size() == sizeof(AttentionQKVParam)) {
                    memcpy(by.second.data(), &qkvParam, sizeof(AttentionQKVParam));
                } else if (by.first == 2 && by.second.size() == sizeof(AttentionSoftmaxParam)) {
                    memcpy(by.second.data(), &softmaxParam, sizeof(AttentionSoftmaxParam));
                }
            }
        }
    }

    auto patchIntBytes = [](MetalReplayEvent& e, int index, int value) {
        for (auto& by : e.bytesArgs) {
            if (by.first == index && by.second.size() == sizeof(int)) {
                memcpy(by.second.data(), &value, sizeof(int));
            }
        }
    };
    // events[0] is the KV copy: its grid is kv-length independent.
    if (sdpaTwoPass) {
        // events[1] = partial, events[2] = buffer barrier, events[3] = reduce.
        auto& partial = mReplayEvents[1];
        partial.grid = MTLSizeMake(mPlan.sdpaKvBlocks, mBatch * (mNumHead / mPlan.sdpaQHeadsPerTg), 1);
        patchIntBytes(mReplayEvents[3], 11, mPlan.sdpaKvBlocks);
    } else if (mPlan.route == AttnRoute::DecodeSdpa) {
        // events[1] = fused sdpa: grid (1, B*head groups) is kv-length
        // independent; kv reaches the kernel via the param rewrite.
    } else if (mPlan.route == AttnRoute::DecodeFusedQkSoftmax) {
        // events[1] = fused qk_softmax (tg width tracks kv); events[2] = qkv
        // (grid is kv-independent).
        auto& fused = mReplayEvents[1];
        int qkGroups = mBatch * (mNumHead / group_size) * seqLenPiece;
        int maxLocalSize = ALIMAX(32, ((int)fused.pipeline.maxTotalThreadsPerThreadgroup / 32) * 32);
        int localSize = qkGroups <= 8 ? ALIMIN(maxLocalSize, ALIMAX(128, ROUND_UP(mKvSeqLen, 32))) :
                        ALIMIN(maxLocalSize, ALIMAX(64, ROUND_UP(UP_DIV(mKvSeqLen, 6), 32)));
        if (mPlan.qkQsplit) {
            localSize = ALIMIN(maxLocalSize, ALIMAX(128, ROUND_UP(UP_DIV(mKvSeqLen, 2), 32)));
        }
        fused.threads = MTLSizeMake(localSize, 1, 1);
    } else {
        // events[1] = qk (short-seq): grid depth + block length track kv.
        // events[2] = softmax, events[3] = qkv: grids kv-length independent
        // (kv length reaches them through the rewritten param buffers).
        auto& qk = mReplayEvents[1];
        int decode_grid_y = mBatch * mNumHead;
        auto gl = [context computeBestGroupAndLocal:qk.pipeline
                                            threads:MTLSizeMake(seqLenPiece, decode_grid_y / group_size, mKvSeqLen)];
        qk.grid = gl.first;
        qk.threads = gl.second;
        patchIntBytes(qk, 6, mKvSeqLen);
    }

    mKVStorage->commit();
    return true;
}

class MetalSparseAttention : public MetalExecution {
    struct Cache {
        static constexpr const char* storageType = "MNN.Metal.Sparse";
        int length = 0;
        id<MTLBuffer> tokens = nil;
        int capacity = 0;
        int kvDim = 0;
        size_t elemBytes = 0;
    };
    struct Params {
        int length, heads, headDim, kvHeads;
        int retained, total, stride;
        int queryOffset, queryCount;
        int maskStride, maskGap, maskMode;
        int splitCount;
        int keepStride;
        int rowStride;
        int inlineKeep;
    };

public:
    MetalSparseAttention(Backend* backend, const Op* op) : MetalExecution(backend), mOp(op) {
        bindSparseAttentionState(mKVCache, backend, op);
    }

    bool onBindState(StateEntry& entry) override { return mKVCache.bindAttentionState(entry); }

    bool onClone(Backend* target, const Op* op, Execution** destination) override {
        if (!destination) {
            return true;
        }
        auto execution = new MetalSparseAttention(target, op);
        *destination = execution;
        return true;
    }

    ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        if (outputs.size() != 1 || !validateIndexedSparseAttention(mOp, inputs)) {
            return INPUT_DATA_ERROR;
        }
        auto mtbn = static_cast<MetalBackend*>(backend());
        const bool useFp16 = mtbn->useFp16InsteadFp32();
        const bool integerMask = inputs[3]->getType().code == halide_type_int;
        const int headDim = inputs[0]->length(3);
        const int group = inputs[0]->length(2) / inputs[1]->length(2);
        if (mPipelinesReady && mCachedFp16 == useFp16 && mCachedIntMask == integerMask &&
            mCachedHeadDim == headDim && mCachedGroup == group) {
            return NO_ERROR;
        }
        auto runtime = const_cast<MetalRuntime*>(mtbn->runtime());
        if (!runtime->supportSimdGroupReduce() || headDim > 1024) {
            return NOT_SUPPORT;
        }
        const std::string scalar = useFp16 ? "half" : "float";
        const std::string scalar4 = useFp16 ? "half4" : "float4";
        const std::string maskType = integerMask ? "int" : scalar;
        const std::string rounds = std::to_string((headDim + 31) / 32);
        const bool vec4 = (headDim % 4 == 0);
        const std::string rounds4 = std::to_string(std::max(1, (headDim / 4 + 31) / 32));
        const std::string qh = std::to_string(group);
        const char* names[] = {"sparse_copy", "sparse_append", "sparse_visible", "sparse_attention_partial",
                               "sparse_attention_reduce", "sparse_keep", "sparse_prefill_fa"};
        mGroup = group;
        mFaCapable = useFp16 && runtime->supportSimdGroupMatrix() &&
                     headDim % 32 == 0 && headDim <= 256 && group >= 1 && group <= 8;
        const std::string headDimStr = std::to_string(headDim);
        for (int index = 0; index < 7; ++index) {
            if (index == 0 || index == 2) {
                auto pipeline = mtbn->sparseCacheUtilityPipeline(names[index], index == 2 && integerMask);
                if (pipeline == nil || pipeline.threadExecutionWidth != 32 ||
                    pipeline.maxTotalThreadsPerThreadgroup < 32) {
                    return NOT_SUPPORT;
                }
                mPipelines[index] = pipeline;
                continue;
            }
            const bool fa = index >= 5;
            if (fa && !mFaCapable) {
                mPipelines[index] = nil;
                continue;
            }
            std::vector<std::string> keys = {names[index], scalar, maskType, rounds, qh, vec4 ? "v4" : "v1"};
            if (fa) {
                keys.emplace_back("fa");
                keys.emplace_back(headDimStr);
            }
            auto pipeline = runtime->findPipeline(keys);
            if (pipeline == nil) {
                if (runtime->pipelineCompileFailed(keys)) {
                    if (fa) { mFaCapable = false; mPipelines[index] = nil; continue; }
                    return NOT_SUPPORT;
                }
                MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
                NSMutableDictionary* macros = [@{
                    @"ftype" : @(scalar.c_str()),
                    @"ftype4" : @(scalar4.c_str()),
                    @"masktype" : @(maskType.c_str()),
                    @"INTEGER_MASK" : @(integerMask ? 1 : 0),
                    @"HEAD_ROUNDS" : @(rounds.c_str()),
                    @"HEAD_VEC4" : @(vec4 ? 1 : 0),
                    @"HEAD_ROUNDS4" : @(rounds4.c_str()),
                    @"QH_PER_TG" : @(qh.c_str()),
                    @"SPARSE_FA" : @(fa ? 1 : 0)
                } mutableCopy];
                if (fa) {
                    [macros setValue:@(headDimStr.c_str()) forKey:@"HEAD_DIM"];
                }
                options.preprocessorMacros = macros;
                pipeline = mtbn->makeComputePipelineWithSourceOption(gSparseAttention(), names[index], options);
                runtime->insertPipeline(keys, pipeline);
            }
            const int minThreads = fa ? group * 32 : 32;
            if (pipeline == nil || pipeline.threadExecutionWidth != 32 ||
                pipeline.maxTotalThreadsPerThreadgroup < minThreads) {
                if (fa) { mFaCapable = false; mPipelines[index] = nil; continue; }
                return NOT_SUPPORT;
            }
            mPipelines[index] = pipeline;
        }
        mFaCapable = mFaCapable && mPipelines[5] != nil && mPipelines[6] != nil;
        mPipelinesReady = true;
        mCachedFp16 = useFp16;
        mCachedIntMask = integerMask;
        mCachedHeadDim = headDim;
        mCachedGroup = group;
        return NO_ERROR;
    }

    ErrorCode onBeforeExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        mParams.length = inputs[0]->length(1);
        mParams.heads = inputs[0]->length(2);
        mParams.headDim = inputs[0]->length(3);
        mParams.kvHeads = inputs[1]->length(2);
        mParams.rowStride = inputs[4]->length(2);

        auto mtbn = static_cast<MetalBackend*>(backend());
        const size_t bytes = mtbn->useFp16InsteadFp32() ? 2 : 4;
        const int64_t kvDim = int64_t(mParams.kvHeads) * mParams.headDim;
        if (kvDim > INT_MAX / 2) {
            return NOT_SUPPORT;
        }
        SparseAttentionStep step;
        auto code = planSparseAttention(mKVCache.context(), mKVCache.length(), mParams.length, step);
        if (code != NO_ERROR) {
            return code;
        }
        const int retained = step.keptLen;
        const int64_t stride = 2 * kvDim;
        mParams.total = step.committedLen;
        code = parseSparseAttentionMaskDims(inputs[3], mParams.length, mParams.total,
                              mParams.maskMode, mParams.maskStride, mParams.maskGap);
        if (code != NO_ERROR) {
            return code;
        }
        if (stride > INT_MAX / mParams.total) {
            return NOT_SUPPORT;
        }
        const bool differentShape = mKVCache->kvDim != kvDim || mKVCache->elemBytes != bytes;
        if (retained > 0 && differentShape) {
            return INPUT_DATA_ERROR;
        }
        mParams.stride = int(stride);
        mParams.retained = retained;

        auto context = (__bridge MNNMetalContext*)mtbn->context();
        id<MTLBuffer> next = mKVCache->tokens;
        int capacity = differentShape ? 0 : mKVCache->capacity;
        if (next == nil || capacity < mParams.total || step.hasCompaction() || differentShape) {
            capacity = step.tokenCapacity(capacity, stride);
            next = [context newDeviceBuffer:size_t(capacity) * stride * bytes access:CPUTransparent];
            if (next == nil) {
                return OUT_OF_MEMORY;
            }
        }

        const int heads = mParams.heads;
        const int headDim = mParams.headDim;
        const int kvHeads = mParams.kvHeads;
        mUseFa = mFaCapable && mParams.length > 1 && mParams.maskMode != 0;
        // Short prefills can evaluate explicit index rows inside FlashAttention without a separate keep buffer.
        const bool inlineKeep = mUseFa && mParams.total <= mParams.rowStride - 1;
        mParams.inlineKeep = inlineKeep ? 1 : 0;
        mParams.keepStride = (mParams.total + 31) / 32;
        const int tile = inlineKeep ? mParams.length : std::min(mParams.length, 64);
        mTile = tile;
        const int maxTokens = std::min(mParams.total, std::max(mParams.rowStride - 1, 1));
        const int fullSplit = std::max(1, std::min(256 / kvHeads, (maxTokens + 31) / 32));
        mParams.splitCount = std::max(1, std::min(fullSplit, 2048 / (kvHeads * tile)));

        const size_t visibleBytes = mParams.maskMode != 0 ? 0 : size_t(tile) * mParams.total * sizeof(int);
        const size_t countBytes = mParams.maskMode != 0 ? 0 : size_t(tile) * sizeof(int);
        const size_t keepBytes = (mUseFa && !inlineKeep) ? size_t(tile) * mParams.keepStride * sizeof(uint32_t) : 0;
        const size_t partialCount = mUseFa ? 0 : size_t(tile) * heads * mParams.splitCount;
        const size_t partialMaxBytes = partialCount * sizeof(float);
        const size_t partialDenomBytes = partialCount * sizeof(float);
        const size_t partialAccBytes = partialCount * headDim * sizeof(float);
        const size_t scratchBytes = visibleBytes + countBytes + keepBytes +
                                    partialMaxBytes + partialDenomBytes + partialAccBytes;
        if (scratchBytes > 0 && (mScratch == nil || mScratch.length < scratchBytes)) {
            const size_t allocation =
                std::max(scratchBytes, size_t(mScratch.length) + std::max<size_t>(mScratch.length / 2, 4096));
            mScratch = [context newDeviceBuffer:allocation access:CPUTransparent];
            if (mScratch == nil) {
                return OUT_OF_MEMORY;
            }
        }
        mCountsOffset = visibleBytes;
        mKeepOffset = visibleBytes + countBytes;
        mPartialMaxOffset = mKeepOffset + keepBytes;
        mPartialDenomOffset = mPartialMaxOffset + partialMaxBytes;
        mPartialAccOffset = mPartialDenomOffset + partialDenomBytes;
        mCopyFrom = retained > 0 && next != mKVCache->tokens ? mKVCache->tokens : nil;
        if (mCopyFrom != nil) {
            mCopyStep = std::move(step);
        }
        mKVCache->tokens = next;
        mKVCache->capacity = capacity;
        mKVCache->kvDim = int(kvDim);
        mKVCache->elemBytes = bytes;
        return NO_ERROR;
    }

    void onAfterExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                        ErrorCode status) override {
        mCopyFrom = nil;
        if (status == NO_ERROR) {
            mKVCache.stage(mParams.total);
        }
    }

    void onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                  id<MTLComputeCommandEncoder> encoder) override {
        auto dispatch = [&](int pipeline, int groupsX, int groupsY = 1) {
            [encoder setComputePipelineState:mPipelines[pipeline]];
            [encoder dispatchThreadgroups:MTLSizeMake(groupsX, groupsY, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        };
        if (mCopyFrom != nil) {
            [encoder setBuffer:mCopyFrom offset:0 atIndex:0];
            [encoder setBuffer:mKVCache->tokens offset:0 atIndex:1];
            std::array<int, 4> offsets{};
            auto copy = [&](int source, int destination, int count) {
                offsets = {source * mParams.stride, destination * mParams.stride, count * mParams.stride, 0};
                [encoder setBytes:offsets.data() length:sizeof(offsets) atIndex:2];
                dispatch(0, (offsets[2] - 1) / 32 + 1);
            };
            mCopyStep.copyRetained(copy);
        }
        MetalBackend::setTensor(inputs[1], encoder, 0);
        MetalBackend::setTensor(inputs[2], encoder, 1);
        [encoder setBuffer:mKVCache->tokens offset:0 atIndex:2];
        [encoder setBytes:&mParams length:sizeof(mParams) atIndex:3];
        const int appendWidth = ((mParams.kvHeads * mParams.headDim) & 3) == 0 ? 4 : 1;
        dispatch(1, (mParams.length * mParams.stride - 1) / (32 * appendWidth) + 1);

        int maskParams[] = {mParams.total, mParams.retained, 0, mParams.maskStride, mParams.maskGap, mParams.maskMode};
        for (int offset = 0; offset < mParams.length; offset += mTile) {
            mParams.queryOffset = offset;
            mParams.queryCount = std::min(mTile, mParams.length - offset);
            if (mParams.maskMode == 0) {
                MetalBackend::setTensor(inputs[3], encoder, 0);
                [encoder setBuffer:mScratch offset:0 atIndex:1];
                [encoder setBuffer:mScratch offset:mCountsOffset atIndex:2];
                maskParams[2] = offset;
                [encoder setBytes:maskParams length:sizeof(maskParams) atIndex:3];
                dispatch(2, mParams.queryCount);
            }
            if (mUseFa) {
                if (!mParams.inlineKeep) {
                    MetalBackend::setTensor(inputs[4], encoder, 0);
                    [encoder setBuffer:mScratch offset:mKeepOffset atIndex:1];
                    [encoder setBytes:&mParams length:sizeof(mParams) atIndex:2];
                    dispatch(5, mParams.queryCount);
                }
                MetalBackend::setTensor(inputs[0], encoder, 0);
                [encoder setBuffer:mKVCache->tokens offset:0 atIndex:1];
                [encoder setBuffer:(mParams.inlineKeep ? mKVCache->tokens : mScratch)
                             offset:(mParams.inlineKeep ? 0 : mKeepOffset)
                            atIndex:2];
                MetalBackend::setTensor(inputs[4], encoder, 3);
                MetalBackend::setTensor(outputs[0], encoder, 4);
                [encoder setBytes:&mParams length:sizeof(mParams) atIndex:5];
                [encoder setComputePipelineState:mPipelines[6]];
                [encoder dispatchThreadgroups:MTLSizeMake((mParams.queryCount + 7) / 8, mParams.kvHeads, 1)
                        threadsPerThreadgroup:MTLSizeMake(mGroup * 32, 1, 1)];
                continue;
            }
            [encoder setBuffer:mKVCache->tokens offset:0 atIndex:0];
            MetalBackend::setTensor(inputs[0], encoder, 1);
            [encoder setBuffer:mScratch offset:0 atIndex:2];
            [encoder setBuffer:mScratch offset:mCountsOffset atIndex:3];
            MetalBackend::setTensor(inputs[4], encoder, 4);
            [encoder setBuffer:mScratch offset:mPartialMaxOffset atIndex:5];
            [encoder setBuffer:mScratch offset:mPartialDenomOffset atIndex:6];
            [encoder setBuffer:mScratch offset:mPartialAccOffset atIndex:7];
            [encoder setBytes:&mParams length:sizeof(mParams) atIndex:8];
            dispatch(3, mParams.kvHeads * mParams.splitCount, mParams.queryCount);

            [encoder setBuffer:mScratch offset:mPartialMaxOffset atIndex:0];
            [encoder setBuffer:mScratch offset:mPartialDenomOffset atIndex:1];
            [encoder setBuffer:mScratch offset:mPartialAccOffset atIndex:2];
            MetalBackend::setTensor(outputs[0], encoder, 3);
            [encoder setBytes:&mParams length:sizeof(mParams) atIndex:4];
            dispatch(4, mParams.heads, mParams.queryCount);
        }
    }

protected:
    bool canRecordEncode() const override { return false; }

private:
    const Op* mOp;
    SparseCacheBinding<Cache> mKVCache;
    Params mParams = {};
    std::array<id<MTLComputePipelineState>, 7> mPipelines;
    id<MTLBuffer> mScratch = nil;
    id<MTLBuffer> mCopyFrom = nil;
    size_t mCountsOffset = 0, mKeepOffset = 0;
    size_t mPartialMaxOffset = 0, mPartialDenomOffset = 0, mPartialAccOffset = 0;
    SparseAttentionStep mCopyStep;
    int mTile = 64;
    int mGroup = 1;
    bool mFaCapable = false;
    bool mUseFa = false;
    bool mPipelinesReady = false;
    bool mCachedFp16 = false;
    bool mCachedIntMask = false;
    int mCachedHeadDim = 0;
    int mCachedGroup = 0;
};


class AttentionBufCreator : public MetalBackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const MNN::Op* op, Backend* backend,
                                const std::vector<Tensor*>& outputs) const override {
        auto param = op->main_as_AttentionParam();
        if (!param) {
            return nullptr;
        }
        if (param->has_token_indices()) {
            if (inputs.size() == 6) {
                return nullptr;
            }
            if (backend->getRuntime()->hint().attention.quantizedKVCache()) {
                MNN_ERROR("Metal sparse attention: quantized KV cache is not supported.\n");
                return nullptr;
            }
            return new MetalSparseAttention(backend, op);
        }
        std::shared_ptr<KVQuantParameter> quantParam;
        if (nullptr != param->mhq_quant() && param->mhq_quant()->size() > 0) {
            MNN_ASSERT(param->mhq_quant()->size() == 4);
            std::vector<float> mhqscale(param->mhq_quant()->size());
            for (int i = 0; i < mhqscale.size(); ++i) {
                mhqscale[i] = param->mhq_quant()->GetAs<TensorQuantInfo>(i)->scale();
            }
            quantParam.reset(new KVQuantParameter);
            quantParam->qScale = mhqscale[0];
            quantParam->kScale = mhqscale[1];
            quantParam->qkScale = mhqscale[2];
            quantParam->vScale = mhqscale[3];
        }
        return new AttentionBufExecution(backend, param->kv_cache(), param->output_c4(), quantParam);
    }
};
REGISTER_METAL_OP_TRANSFORMER_CREATOR(AttentionBufCreator, OpType_Attention);

} // namespace MNN
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
#endif
