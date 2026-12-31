//
//  LinearAttentionTest.cpp
//  MNNTests
//
//  Created by MNN on 2026/02/11.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Executor.hpp>
#include <MNN/expr/ExecutorScope.hpp>
#include <MNN/expr/Module.hpp>
#include "core/OpCommonUtils.hpp"
#include "core/StatePolicies.hpp"
#include "RuntimeAttr.hpp"
#include "MNNTestSuite.h"
#include "TestUtils.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <numeric>
#include <algorithm>
#include <tuple>
#include <sys/stat.h>
#if defined(__APPLE__) || (defined(MNN_USE_RVV) && defined(__linux__))
#include <cerrno>
#include <cstdlib>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#if defined(MNN_USE_RVV) && defined(__linux__)
#include <signal.h>
#include <sys/resource.h>
#endif

using namespace MNN::Express;

// ─── Naive reference implementation of the Gated Delta Rule ───
// This function replicates the full pipeline: Conv1D + SiLU → Split QKV → GQA → L2Norm → Gated Delta Rule
// All shapes follow the convention used in CPULinearAttention.cpp.

struct NaiveLinearAttention {
    // Conv1D state: [B, D, convStateSize]
    std::vector<float> convState;
    // Recurrent state S: [B, H, d_k, d_v]
    std::vector<float> rnnState;
    bool initialized = false;

    int B, D, convStateSize, H, dk, dv;

    void init(int batch, int convDim, int convKernel, int numVHeads, int headKDim, int headVDim) {
        B = batch;
        D = convDim;
        convStateSize = convKernel - 1;
        H = numVHeads;
        dk = headKDim;
        dv = headVDim;
        convState.assign(B * D * convStateSize, 0.0f);
        rnnState.assign(B * H * dk * dv, 0.0f);
        initialized = true;
    }

    // qkv: [B, D, L], gate: [B, L, H], beta: [B, L, H], convW: [D, 1, K]
    // output: [B, L, H_v, d_v]
    std::vector<float> forward(
        const float* qkvPtr, const float* gatePtr, const float* betaPtr, const float* convWPtr,
        int batch, int L, int convDim, int K_conv,
        int numKHeads, int numVHeads, int headKDim, int headVDim,
        bool useL2Norm)
    {
        const int key_dim = numKHeads * headKDim;
        const int val_dim = numVHeads * headVDim;
        const int gqa_factor = (numVHeads > numKHeads) ? (numVHeads / numKHeads) : 1;
        const int HH = numVHeads;
        const int ddk = headKDim;
        const int ddv = headVDim;

        // Step 1: Build conv_input = cat(convState, qkv) along dim L
        const int totalLen = convStateSize + L;
        std::vector<float> convInput(B * D * totalLen, 0.0f);

        for (int b = 0; b < B; ++b) {
            for (int d = 0; d < D; ++d) {
                float* dst = convInput.data() + b * D * totalLen + d * totalLen;
                const float* stateChannel = convState.data() + b * D * convStateSize + d * convStateSize;
                ::memcpy(dst, stateChannel, convStateSize * sizeof(float));
                const float* inputChannel = qkvPtr + b * D * L + d * L;
                ::memcpy(dst + convStateSize, inputChannel, L * sizeof(float));
            }
        }

        // Depthwise Conv1D padding=0, output length = L
        std::vector<float> convOut(B * D * L, 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int d = 0; d < D; ++d) {
                const float* src = convInput.data() + b * D * totalLen + d * totalLen;
                const float* weight = convWPtr + d * K_conv;
                float* out = convOut.data() + b * D * L + d * L;
                for (int l = 0; l < L; ++l) {
                    float sum = 0.0f;
                    for (int k = 0; k < K_conv; ++k) {
                        sum += src[l + k] * weight[k];
                    }
                    float sigmoid_val = 1.0f / (1.0f + expf(-sum));
                    out[l] = sum * sigmoid_val;
                }
            }
        }

        // Update convState
        for (int b = 0; b < B; ++b) {
            for (int d = 0; d < D; ++d) {
                const float* src = convInput.data() + b * D * totalLen + d * totalLen + (totalLen - convStateSize);
                float* dst = convState.data() + b * D * convStateSize + d * convStateSize;
                ::memcpy(dst, src, convStateSize * sizeof(float));
            }
        }

        // Step 2: Split Q, K, V with GQA expansion
        std::vector<float> Q(B * L * HH * ddk, 0.0f);
        std::vector<float> K(B * L * HH * ddk, 0.0f);
        std::vector<float> V(B * L * HH * ddv, 0.0f);

        for (int b = 0; b < B; ++b) {
            for (int l = 0; l < L; ++l) {
                for (int h = 0; h < numKHeads; ++h) {
                    for (int di = 0; di < ddk; ++di) {
                        int srcChannel = h * ddk + di;
                        float val = convOut[b * D * L + srcChannel * L + l];
                        for (int r = 0; r < gqa_factor; ++r) {
                            int dstHead = h * gqa_factor + r;
                            Q[(b * L + l) * HH * ddk + dstHead * ddk + di] = val;
                        }
                    }
                }
                for (int h = 0; h < numKHeads; ++h) {
                    for (int di = 0; di < ddk; ++di) {
                        int srcChannel = key_dim + h * ddk + di;
                        float val = convOut[b * D * L + srcChannel * L + l];
                        for (int r = 0; r < gqa_factor; ++r) {
                            int dstHead = h * gqa_factor + r;
                            K[(b * L + l) * HH * ddk + dstHead * ddk + di] = val;
                        }
                    }
                }
                for (int h = 0; h < numVHeads; ++h) {
                    for (int di = 0; di < ddv; ++di) {
                        int srcChannel = 2 * key_dim + h * ddv + di;
                        float val = convOut[b * D * L + srcChannel * L + l];
                        V[(b * L + l) * HH * ddv + h * ddv + di] = val;
                    }
                }
            }
        }

        // Step 3: L2 Norm
        if (useL2Norm) {
            const float eps = 1e-6f;
            for (int i = 0; i < B * L * HH; ++i) {
                float* qHead = Q.data() + i * ddk;
                float sumSq = 0.0f;
                for (int di = 0; di < ddk; ++di) sumSq += qHead[di] * qHead[di];
                float invNorm = 1.0f / sqrtf(sumSq + eps);
                for (int di = 0; di < ddk; ++di) qHead[di] *= invNorm;

                float* kHead = K.data() + i * ddk;
                sumSq = 0.0f;
                for (int di = 0; di < ddk; ++di) sumSq += kHead[di] * kHead[di];
                invNorm = 1.0f / sqrtf(sumSq + eps);
                for (int di = 0; di < ddk; ++di) kHead[di] *= invNorm;
            }
        }

        // Step 4: Scale Q
        const float qScale = 1.0f / sqrtf((float)ddk);
        for (int i = 0; i < B * L * HH * ddk; ++i) {
            Q[i] *= qScale;
        }

        // Step 5: Gated Delta Rule with persistent state
        std::vector<float> output(B * L * HH * ddv, 0.0f);

        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < L; ++t) {
                for (int h = 0; h < HH; ++h) {
                    float* state = rnnState.data() + (b * HH + h) * ddk * ddv;

                    const float* q_t = Q.data() + (b * L + t) * HH * ddk + h * ddk;
                    const float* k_t = K.data() + (b * L + t) * HH * ddk + h * ddk;
                    const float* v_t = V.data() + (b * L + t) * HH * ddv + h * ddv;
                    float g_t = gatePtr[b * L * HH + t * HH + h];
                    float beta_t = betaPtr[b * L * HH + t * HH + h];

                    // Decay
                    float decay = expf(g_t);
                    for (int i = 0; i < ddk * ddv; ++i) state[i] *= decay;

                    // Read: v_pred = S^T @ k_t
                    std::vector<float> v_pred(ddv, 0.0f);
                    for (int di = 0; di < ddk; ++di) {
                        for (int dj = 0; dj < ddv; ++dj) {
                            v_pred[dj] += state[di * ddv + dj] * k_t[di];
                        }
                    }

                    // Delta
                    std::vector<float> delta(ddv);
                    for (int dj = 0; dj < ddv; ++dj) {
                        delta[dj] = beta_t * (v_t[dj] - v_pred[dj]);
                    }

                    // Write: S += k_t @ delta^T
                    for (int di = 0; di < ddk; ++di) {
                        for (int dj = 0; dj < ddv; ++dj) {
                            state[di * ddv + dj] += k_t[di] * delta[dj];
                        }
                    }

                    // Query: o_t = S^T @ q_t
                    float* o_t = output.data() + (b * L + t) * HH * ddv + h * ddv;
                    for (int dj = 0; dj < ddv; ++dj) {
                        float sum = 0.0f;
                        for (int di = 0; di < ddk; ++di) {
                            sum += state[di * ddv + dj] * q_t[di];
                        }
                        o_t[dj] = sum;
                    }
                }
            }
        }

        return output;
    }
};

// ─── Helper: create a LinearAttention Module via FlatBuffers ───
static std::shared_ptr<Module> _makeLinearAttentionModule(
    int numKHeads, int numVHeads, int headKDim, int headVDim, bool useL2Norm,
    const std::string& attnType = "gated_delta_rule", bool forceOpenCLBuffer = false,
    bool gateFold = false, const std::vector<float>& gateCoef = std::vector<float>(),
    const std::vector<float>& gateBias = std::vector<float>(), int numThread = 1, int layers = 1)
{
    auto qkv      = _Input();
    auto gate     = _Input();
    auto beta     = _Input();
    auto convW    = _Input();

    std::shared_ptr<MNN::OpT> op(new MNN::OpT);
    op->type = MNN::OpType_LinearAttention;
    op->main.type = MNN::OpParameter_LinearAttentionParam;
    op->main.value = new MNN::LinearAttentionParamT;
    auto* param = op->main.AsLinearAttentionParam();
    param->attn_type    = attnType;
    param->num_k_heads  = numKHeads;
    param->num_v_heads  = numVHeads;
    param->head_k_dim   = headKDim;
    param->head_v_dim   = headVDim;
    param->use_qk_l2norm = useL2Norm;
    param->gate_fold    = gateFold;
    param->gate_coef    = gateCoef;
    param->gate_bias    = gateBias;

    std::vector<VARP> outputs;
    for (int i = 0; i < layers; ++i) {
        outputs.emplace_back(Variable::create(Expr::create(op.get(), {qkv, gate, beta, convW})));
    }
    auto buffer = Variable::save(outputs);

    MNN::ScheduleConfig config;
    auto status = MNNTestSuite::get()->pStaus;
    config.type = (MNNForwardType)status.forwardType;
    MNN::BackendConfig bnConfig;
    bnConfig.memory    = (MNN::BackendConfig::MemoryMode)status.memory;
    bnConfig.precision = (MNN::BackendConfig::PrecisionMode)status.precision;
    bnConfig.power     = (MNN::BackendConfig::PowerMode)status.power;
    config.backendConfig = &bnConfig;
    config.numThread = forceOpenCLBuffer && status.forwardType == MNN_FORWARD_OPENCL
                           ? MNN_GPU_MEMORY_BUFFER | MNN_GPU_TUNING_WIDE
                           : numThread;

    std::shared_ptr<Executor::RuntimeManager> rtmgr(Executor::RuntimeManager::createRuntimeManager(config));
    std::shared_ptr<Module> m(Module::load({}, {}, (uint8_t*)buffer.data(), buffer.size(), rtmgr));
    return m;
}

// ─── Helper: generate deterministic float data ───
static void fillDeterministic(float* data, int size, float scale = 0.1f, float offset = 0.0f) {
    for (int i = 0; i < size; ++i) {
        data[i] = ((i % 17) - 8) * scale + offset;
    }
}

// ─── Helper: generate conv weight (small values so conv output stays reasonable) ───
static void fillConvWeight(float* data, int size) {
    for (int i = 0; i < size; ++i) {
        data[i] = ((i % 7) - 3) * 0.05f;
    }
}

// ─── Helper: generate gate values (negative, for exp decay < 1) ───
static void fillGate(float* data, int size) {
    for (int i = 0; i < size; ++i) {
        data[i] = -0.1f * ((i % 5) + 1);  // range [-0.1, -0.5]
    }
}

// ─── Helper: generate beta values (learning rate in [0, 1]) ───
static void fillBeta(float* data, int size) {
    for (int i = 0; i < size; ++i) {
        data[i] = 0.1f * ((i % 9) + 1);  // range [0.1, 0.9]
    }
}

// ─── Test class ───
class LinearAttentionTest : public MNNTestCase {
public:
    LinearAttentionTest() = default;
    virtual ~LinearAttentionTest() = default;

    virtual bool run(int precision) {
        // Test parameters
        const int B = 1;
        const int numKHeads = 2;
        const int numVHeads = 2;
        const int headKDim  = 4;
        const int headVDim  = 4;
        const int K_conv    = 4;  // conv kernel size
        const int key_dim   = numKHeads * headKDim;
        const int val_dim   = numVHeads * headVDim;
        const int D         = 2 * key_dim + val_dim;  // conv_dim
        const bool useL2Norm = true;
        const float tolerance = 0.001f;

        // ─── Test 1: Prefill (seq_len > 1) ───
        {
            const int L = 4;

            // Create Module
            auto module = _makeLinearAttentionModule(numKHeads, numVHeads, headKDim, headVDim, useL2Norm);
            if (!module) {
                MNN_PRINT("Error: Failed to create LinearAttention module\n");
                return false;
            }

            // Prepare inputs
            auto qkvVar  = _Input({B, D, L}, NCHW, halide_type_of<float>());
            auto gateVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
            auto betaVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
            auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());

            fillDeterministic(qkvVar->writeMap<float>(),  B * D * L, 0.1f);
            fillGate(gateVar->writeMap<float>(), B * L * numVHeads);
            fillBeta(betaVar->writeMap<float>(), B * L * numVHeads);
            fillConvWeight(convWVar->writeMap<float>(), D * 1 * K_conv);

            // Naive reference
            NaiveLinearAttention naive;
            naive.init(B, D, K_conv, numVHeads, headKDim, headVDim);
            auto expected = naive.forward(
                qkvVar->readMap<float>(), gateVar->readMap<float>(),
                betaVar->readMap<float>(), convWVar->readMap<float>(),
                B, L, D, K_conv, numKHeads, numVHeads, headKDim, headVDim, useL2Norm);

            // Run MNN op
            auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
            if (outputs.empty()) {
                MNN_PRINT("Error: LinearAttention module returned empty output\n");
                return false;
            }
            auto output = outputs[0];
            const float* resultPtr = output->readMap<float>();
            const int outSize = B * L * numVHeads * headVDim;

            // Compare
            for (int i = 0; i < outSize; ++i) {
                float diff = fabs(resultPtr[i] - expected[i]);
                if (!std::isfinite(diff) || diff > tolerance) {
                    MNN_PRINT("Prefill Test FAILED at index %d: expected %.6f, got %.6f (diff=%.6f)\n",
                              i, expected[i], resultPtr[i], diff);
                    return false;
                }
            }
            MNN_PRINT("LinearAttention Prefill Test (L=%d) PASSED\n", L);
        }

        // ─── Test 2: Multi-step decode (seq_len = 1, tests state persistence) ───
        {
            const int decodeSteps = 4;

            auto module = _makeLinearAttentionModule(numKHeads, numVHeads, headKDim, headVDim, useL2Norm);
            if (!module) {
                MNN_PRINT("Error: Failed to create LinearAttention module for decode test\n");
                return false;
            }

            NaiveLinearAttention naive;
            naive.init(B, D, K_conv, numVHeads, headKDim, headVDim);

            auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());
            fillConvWeight(convWVar->writeMap<float>(), D * 1 * K_conv);

            for (int step = 0; step < decodeSteps; ++step) {
                const int L = 1;

                auto qkvVar  = _Input({B, D, L}, NCHW, halide_type_of<float>());
                auto gateVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
                auto betaVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());

                // Slightly different input per step
                fillDeterministic(qkvVar->writeMap<float>(),  B * D * L, 0.1f, 0.01f * step);
                fillGate(gateVar->writeMap<float>(), B * L * numVHeads);
                fillBeta(betaVar->writeMap<float>(), B * L * numVHeads);

                // Naive reference
                auto expected = naive.forward(
                    qkvVar->readMap<float>(), gateVar->readMap<float>(),
                    betaVar->readMap<float>(), convWVar->readMap<float>(),
                    B, L, D, K_conv, numKHeads, numVHeads, headKDim, headVDim, useL2Norm);

                // Run MNN op
                auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
                if (outputs.empty()) {
                    MNN_PRINT("Error: Decode step %d returned empty output\n", step);
                    return false;
                }
                auto output = outputs[0];
                const float* resultPtr = output->readMap<float>();
                const int outSize = B * L * numVHeads * headVDim;

                for (int i = 0; i < outSize; ++i) {
                    float diff = fabs(resultPtr[i] - expected[i]);
                    if (!std::isfinite(diff) || diff > tolerance) {
                        MNN_PRINT("Decode Test FAILED at step %d, index %d: expected %.6f, got %.6f (diff=%.6f)\n",
                                  step, i, expected[i], resultPtr[i], diff);
                        return false;
                    }
                }
            }
            MNN_PRINT("LinearAttention Multi-step Decode Test (%d steps) PASSED\n", decodeSteps);
        }

        // ─── Test 3: Without L2 Normalization ───
        {
            const int L = 3;
            const bool noL2Norm = false;

            auto module = _makeLinearAttentionModule(numKHeads, numVHeads, headKDim, headVDim, noL2Norm);
            if (!module) {
                MNN_PRINT("Error: Failed to create LinearAttention module (no L2)\n");
                return false;
            }

            auto qkvVar   = _Input({B, D, L}, NCHW, halide_type_of<float>());
            auto gateVar  = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
            auto betaVar  = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
            auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());

            fillDeterministic(qkvVar->writeMap<float>(),  B * D * L, 0.05f);
            fillGate(gateVar->writeMap<float>(), B * L * numVHeads);
            fillBeta(betaVar->writeMap<float>(), B * L * numVHeads);
            fillConvWeight(convWVar->writeMap<float>(), D * 1 * K_conv);

            NaiveLinearAttention naive;
            naive.init(B, D, K_conv, numVHeads, headKDim, headVDim);
            auto expected = naive.forward(
                qkvVar->readMap<float>(), gateVar->readMap<float>(),
                betaVar->readMap<float>(), convWVar->readMap<float>(),
                B, L, D, K_conv, numKHeads, numVHeads, headKDim, headVDim, noL2Norm);

            auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
            if (outputs.empty()) {
                MNN_PRINT("Error: LinearAttention module (no L2) returned empty output\n");
                return false;
            }
            auto output = outputs[0];
            const float* resultPtr = output->readMap<float>();
            const int outSize = B * L * numVHeads * headVDim;

            for (int i = 0; i < outSize; ++i) {
                float diff = fabs(resultPtr[i] - expected[i]);
                if (!std::isfinite(diff) || diff > tolerance) {
                    MNN_PRINT("No-L2Norm Test FAILED at index %d: expected %.6f, got %.6f (diff=%.6f)\n",
                              i, expected[i], resultPtr[i], diff);
                    return false;
                }
            }
            MNN_PRINT("LinearAttention No-L2Norm Test (L=%d) PASSED\n", L);
        }

        // Qwen3.5 prefill. L=17 exercises a full RVV block plus its one-token tail.
        // L=192 and L=100 cover exact and partial 64-token blocks.
        {
            const int numHeads = 16;
            const int wideKDim = 128, wideVDim = 128;
            const int wideKeyDim = numHeads * wideKDim;
            const int wideD = 2 * wideKeyDim + numHeads * wideVDim;
            // Relative to the output scale (see below).  The deviation from the
            // sequential reference measures 0.16~0.23% at both fp16 and fp32
            // storage, i.e. it comes from the chunked reassociation rather than
            // precision, so one 1% band covers both with ~4x headroom.
            const float wideTolerance = 0.01f;

            for (int L : {17, 192, 100}) {
                auto module = _makeLinearAttentionModule(numHeads, numHeads, wideKDim, wideVDim, useL2Norm);
                if (!module) {
                    MNN_PRINT("Error: Failed to create chunk64 LinearAttention module\n");
                    return false;
                }

                auto qkvVar   = _Input({B, wideD, L}, NCHW, halide_type_of<float>());
                auto gateVar  = _Input({B, L, numHeads}, NCHW, halide_type_of<float>());
                auto betaVar  = _Input({B, L, numHeads}, NCHW, halide_type_of<float>());
                auto convWVar = _Input({wideD, 1, K_conv}, NCHW, halide_type_of<float>());

                fillDeterministic(qkvVar->writeMap<float>(), B * wideD * L, 0.03f);
                fillGate(gateVar->writeMap<float>(), B * L * numHeads);
                fillBeta(betaVar->writeMap<float>(), B * L * numHeads);
                fillConvWeight(convWVar->writeMap<float>(), wideD * K_conv);

                NaiveLinearAttention naive;
                naive.init(B, wideD, K_conv, numHeads, wideKDim, wideVDim);
                auto expected = naive.forward(
                    qkvVar->readMap<float>(), gateVar->readMap<float>(),
                    betaVar->readMap<float>(), convWVar->readMap<float>(),
                    B, L, wideD, K_conv, numHeads, numHeads, wideKDim, wideVDim, useL2Norm);

                auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
                if (outputs.empty()) {
                    MNN_PRINT("Error: chunk64 prefill (L=%d) returned empty output\n", L);
                    return false;
                }
                const float* resultPtr = outputs[0]->readMap<float>();
                const int outSize = B * L * numHeads * wideVDim;

                // An absolute tolerance is vacuous here: the reference outputs
                // are far below 1.0, so scale the comparison by the observed
                // magnitude and refuse a degenerate scale outright.
                float scale = 0.0f;
                for (int i = 0; i < outSize; ++i) {
                    scale = std::max(scale, fabsf(expected[i]));
                }
                if (scale < 1e-3f) {
                    MNN_PRINT("Chunk64 Prefill (L=%d) reference is degenerate (max=%g)\n", L, scale);
                    return false;
                }
                float maxDiff = 0.0f;
                int worst = 0;
                for (int i = 0; i < outSize; ++i) {
                    float diff = fabs(resultPtr[i] - expected[i]);
                    if (!std::isfinite(diff)) {
                        MNN_ERROR("Non-finite prefill result at L=%d index=%d\n", L, i);
                        return false;
                    }
                    if (diff > maxDiff) {
                        maxDiff = diff;
                        worst = i;
                    }
                }
                if (maxDiff > wideTolerance * scale) {
                    MNN_PRINT("Chunk64 Prefill FAILED (L=%d) at index %d: expected %.6f, got %.6f (diff=%.6f, scale=%.6f, rel=%.4f%%)\n",
                              L, worst, expected[worst], resultPtr[worst], maxDiff, scale,
                              100.0f * maxDiff / scale);
                    return false;
                }
                MNN_PRINT("LinearAttention Chunk64 Prefill (L=%d, dk=dv=128, H=16) PASSED (max rel dev %.4f%%)\n",
                          L, 100.0f * maxDiff / scale);
            }
        }

        return true;
    }
};

MNNTestSuiteRegister(LinearAttentionTest, "op/linear_attention");

static VARP makeC4TokenChannelInput(const std::vector<float>& logical, int tokenCount, int channels,
                                    bool channelMajor) {
    std::vector<float> packed(UP_DIV(channels, 4) * tokenCount * 4, 0.0f);
    for (int t = 0; t < tokenCount; ++t) {
        for (int c = 0; c < channels; ++c) {
            int logicalIndex = channelMajor ? c * tokenCount + t : t * channels + c;
            int packedIndex = ((c / 4) * tokenCount + t) * 4 + c % 4;
            packed[packedIndex] = logical[logicalIndex];
        }
    }
    auto input = _Input({tokenCount, channels, 1, 1}, NC4HW4, halide_type_of<float>());
    ::memcpy(input->writeMap<float>(), packed.data(), packed.size() * sizeof(float));
    input->unMap();
    return input;
}

class LinearAttentionC4TailTest : public MNNTestCase {
public:
    virtual ~LinearAttentionC4TailTest() = default;

    virtual bool run(int precision) {
        const int B = 1;
        const int L = 3;
        const int numKHeads = 1;
        const int numVHeads = 3;
        const int headKDim = 4;
        const int headVDim = 5;
        const int kernelSize = 4;
        const int keyDim = numKHeads * headKDim;
        const int valueDim = numVHeads * headVDim;
        const int convDim = 2 * keyDim + valueDim;

        std::vector<float> qkv(B * convDim * L);
        std::vector<float> gate(B * L * numVHeads);
        std::vector<float> beta(B * L * numVHeads);
        std::vector<float> convWeight(convDim * kernelSize);
        fillDeterministic(qkv.data(), qkv.size(), 0.05f);
        fillGate(gate.data(), gate.size());
        fillBeta(beta.data(), beta.size());
        fillConvWeight(convWeight.data(), convWeight.size());

        NaiveLinearAttention naive;
        naive.init(B, convDim, kernelSize, numVHeads, headKDim, headVDim);
        auto expected = naive.forward(qkv.data(), gate.data(), beta.data(), convWeight.data(), B, L, convDim,
                                      kernelSize, numKHeads, numVHeads, headKDim, headVDim, true);

        auto qkvVar = makeC4TokenChannelInput(qkv, L, convDim, true);
        auto gateVar = makeC4TokenChannelInput(gate, L, numVHeads, false);
        auto betaVar = makeC4TokenChannelInput(beta, L, numVHeads, false);
        auto convWeightVar = _Input({convDim, 1, kernelSize}, NCHW, halide_type_of<float>());
        ::memcpy(convWeightVar->writeMap<float>(), convWeight.data(), convWeight.size() * sizeof(float));
        convWeightVar->unMap();

        auto module = _makeLinearAttentionModule(numKHeads, numVHeads, headKDim, headVDim, true);
        if (!module) {
            return false;
        }
        auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWeightVar});
        if (outputs.empty()) {
            return false;
        }
        const float* result = outputs[0]->readMap<float>();
        const int outputTokens = L * numVHeads;
        for (int token = 0; token < outputTokens; ++token) {
            for (int d = 0; d < headVDim; ++d) {
                int packedIndex = ((d / 4) * outputTokens + token) * 4 + d % 4;
                int logicalIndex = token * headVDim + d;
                if (!(fabs(result[packedIndex] - expected[logicalIndex]) <= 0.02f)) {
                    MNN_ERROR("LinearAttention C4 tail failed at token=%d, channel=%d: expected=%f, actual=%f\n",
                              token, d, expected[logicalIndex], result[packedIndex]);
                    return false;
                }
            }
        }
        return true;
    }
};

MNNTestSuiteRegister(LinearAttentionC4TailTest, "op/linear_attention_c4_tail");

// ─── Decode fast path test: focuses on L=1 correctness and state consistency ───
class LinearAttentionDecodeTest : public MNNTestCase {
public:
    LinearAttentionDecodeTest() = default;
    virtual ~LinearAttentionDecodeTest() = default;

    virtual bool run(int precision) {
        const float tolerance = 0.001f;

        // ─── Test 1: Single decode step (L=1) basic correctness ───
        {
            const int B = 1, numKHeads = 2, numVHeads = 2;
            const int headKDim = 8, headVDim = 8, K_conv = 4;
            const int key_dim = numKHeads * headKDim;
            const int val_dim = numVHeads * headVDim;
            const int D = 2 * key_dim + val_dim;
            const int L = 1;

            auto module = _makeLinearAttentionModule(numKHeads, numVHeads, headKDim, headVDim, true);
            if (!module) {
                MNN_PRINT("Error: Failed to create module for decode single step test\n");
                return false;
            }

            auto qkvVar = _Input({B, D, L}, NCHW, halide_type_of<float>());
            auto gateVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
            auto betaVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
            auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());

            fillDeterministic(qkvVar->writeMap<float>(), B * D * L, 0.1f);
            fillGate(gateVar->writeMap<float>(), B * L * numVHeads);
            fillBeta(betaVar->writeMap<float>(), B * L * numVHeads);
            fillConvWeight(convWVar->writeMap<float>(), D * 1 * K_conv);

            NaiveLinearAttention naive;
            naive.init(B, D, K_conv, numVHeads, headKDim, headVDim);
            auto expected = naive.forward(qkvVar->readMap<float>(), gateVar->readMap<float>(),
                                          betaVar->readMap<float>(), convWVar->readMap<float>(), B, L, D, K_conv,
                                          numKHeads, numVHeads, headKDim, headVDim, true);

            auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
            if (outputs.empty()) {
                MNN_PRINT("Error: Decode single step returned empty output\n");
                return false;
            }
            const float* resultPtr = outputs[0]->readMap<float>();
            const int outSize = B * L * numVHeads * headVDim;

            for (int i = 0; i < outSize; ++i) {
                float diff = fabs(resultPtr[i] - expected[i]);
                if (!std::isfinite(diff) || diff > tolerance) {
                    MNN_PRINT("Decode single step FAILED at index %d: expected %.6f, got %.6f (diff=%.6f)\n", i,
                              expected[i], resultPtr[i], diff);
                    return false;
                }
            }
            MNN_PRINT("LinearAttention Decode single step (dk=%d, dv=%d) PASSED\n", headKDim, headVDim);
        }

        // ─── Test 2: Prefill then multi-step decode (state continuity) ───
        {
            const int B = 1, numKHeads = 2, numVHeads = 2;
            const int headKDim = 4, headVDim = 4, K_conv = 1;
            const int key_dim = numKHeads * headKDim;
            const int val_dim = numVHeads * headVDim;
            const int D = 2 * key_dim + val_dim;
            const int prefillLen = 3;
            const int decodeSteps = 6;

            auto module = _makeLinearAttentionModule(numKHeads, numVHeads, headKDim, headVDim, true);
            if (!module) {
                MNN_PRINT("Error: Failed to create module for prefill+decode test\n");
                return false;
            }

            NaiveLinearAttention naive;
            naive.init(B, D, K_conv, numVHeads, headKDim, headVDim);

            auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());
            fillConvWeight(convWVar->writeMap<float>(), D * 1 * K_conv);

            // Prefill phase
            {
                auto qkvVar = _Input({B, D, prefillLen}, NCHW, halide_type_of<float>());
                auto gateVar = _Input({B, prefillLen, numVHeads}, NCHW, halide_type_of<float>());
                auto betaVar = _Input({B, prefillLen, numVHeads}, NCHW, halide_type_of<float>());

                fillDeterministic(qkvVar->writeMap<float>(), B * D * prefillLen, 0.08f, 0.02f);
                fillGate(gateVar->writeMap<float>(), B * prefillLen * numVHeads);
                fillBeta(betaVar->writeMap<float>(), B * prefillLen * numVHeads);

                auto expected = naive.forward(qkvVar->readMap<float>(), gateVar->readMap<float>(),
                                              betaVar->readMap<float>(), convWVar->readMap<float>(), B, prefillLen, D,
                                              K_conv, numKHeads, numVHeads, headKDim, headVDim, true);

                auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
                if (outputs.empty()) {
                    MNN_PRINT("Error: Prefill phase returned empty output\n");
                    return false;
                }
                const float* resultPtr = outputs[0]->readMap<float>();
                const int outSize = B * prefillLen * numVHeads * headVDim;

                for (int i = 0; i < outSize; ++i) {
                    float diff = fabs(resultPtr[i] - expected[i]);
                    if (!std::isfinite(diff) || diff > tolerance) {
                        MNN_PRINT("Prefill+Decode: Prefill FAILED at index %d: expected %.6f, got %.6f\n", i,
                                  expected[i], resultPtr[i]);
                        return false;
                    }
                }
            }

            // Decode phase (L=1 per step, state should carry over from prefill)
            for (int step = 0; step < decodeSteps; ++step) {
                const int L = 1;
                auto qkvVar = _Input({B, D, L}, NCHW, halide_type_of<float>());
                auto gateVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
                auto betaVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());

                fillDeterministic(qkvVar->writeMap<float>(), B * D * L, 0.1f, 0.03f * step);
                fillGate(gateVar->writeMap<float>(), B * L * numVHeads);
                fillBeta(betaVar->writeMap<float>(), B * L * numVHeads);

                auto expected = naive.forward(qkvVar->readMap<float>(), gateVar->readMap<float>(),
                                              betaVar->readMap<float>(), convWVar->readMap<float>(), B, L, D, K_conv,
                                              numKHeads, numVHeads, headKDim, headVDim, true);

                auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
                if (outputs.empty()) {
                    MNN_PRINT("Error: Decode step %d returned empty output\n", step);
                    return false;
                }
                const float* resultPtr = outputs[0]->readMap<float>();
                const int outSize = B * L * numVHeads * headVDim;

                for (int i = 0; i < outSize; ++i) {
                    float diff = fabs(resultPtr[i] - expected[i]);
                    if (!std::isfinite(diff) || diff > tolerance) {
                        MNN_PRINT("Prefill+Decode: Decode step %d FAILED at index %d: expected %.6f, got %.6f\n", step,
                                  i, expected[i], resultPtr[i]);
                        return false;
                    }
                }
            }
            MNN_PRINT("LinearAttention Prefill(%d)+Decode(%d steps) state continuity PASSED\n", prefillLen,
                      decodeSteps);
        }

        // ─── Test 3: Decode without L2 Norm ───
        {
            const int B = 1, numKHeads = 2, numVHeads = 2;
            const int headKDim = 4, headVDim = 4, K_conv = 4;
            const int key_dim = numKHeads * headKDim;
            const int val_dim = numVHeads * headVDim;
            const int D = 2 * key_dim + val_dim;
            const int decodeSteps = 4;

            auto module = _makeLinearAttentionModule(numKHeads, numVHeads, headKDim, headVDim, false);
            if (!module) {
                MNN_PRINT("Error: Failed to create module for decode no-L2 test\n");
                return false;
            }

            NaiveLinearAttention naive;
            naive.init(B, D, K_conv, numVHeads, headKDim, headVDim);

            auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());
            fillConvWeight(convWVar->writeMap<float>(), D * 1 * K_conv);

            for (int step = 0; step < decodeSteps; ++step) {
                const int L = 1;
                auto qkvVar = _Input({B, D, L}, NCHW, halide_type_of<float>());
                auto gateVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
                auto betaVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());

                fillDeterministic(qkvVar->writeMap<float>(), B * D * L, 0.05f, 0.02f * step);
                fillGate(gateVar->writeMap<float>(), B * L * numVHeads);
                fillBeta(betaVar->writeMap<float>(), B * L * numVHeads);

                auto expected = naive.forward(qkvVar->readMap<float>(), gateVar->readMap<float>(),
                                              betaVar->readMap<float>(), convWVar->readMap<float>(), B, L, D, K_conv,
                                              numKHeads, numVHeads, headKDim, headVDim, false);

                auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
                if (outputs.empty()) {
                    MNN_PRINT("Error: Decode no-L2 step %d returned empty output\n", step);
                    return false;
                }
                const float* resultPtr = outputs[0]->readMap<float>();
                const int outSize = B * L * numVHeads * headVDim;

                for (int i = 0; i < outSize; ++i) {
                    float diff = fabs(resultPtr[i] - expected[i]);
                    if (!std::isfinite(diff) || diff > tolerance) {
                        MNN_PRINT("Decode no-L2 step %d FAILED at index %d: expected %.6f, got %.6f\n", step, i,
                                  expected[i], resultPtr[i]);
                        return false;
                    }
                }
            }
            MNN_PRINT("LinearAttention Decode no-L2Norm (%d steps) PASSED\n", decodeSteps);
        }

        // ─── Test 4: Decode with GQA (numVHeads > numKHeads) ───
        {
            const int B = 1, numKHeads = 2, numVHeads = 4;
            const int headKDim = 4, headVDim = 4, K_conv = 4;
            const int key_dim = numKHeads * headKDim;
            const int val_dim = numVHeads * headVDim;
            const int D = 2 * key_dim + val_dim;
            const int decodeSteps = 3;

            auto module = _makeLinearAttentionModule(numKHeads, numVHeads, headKDim, headVDim, true);
            if (!module) {
                MNN_PRINT("Error: Failed to create module for decode GQA test\n");
                return false;
            }

            NaiveLinearAttention naive;
            naive.init(B, D, K_conv, numVHeads, headKDim, headVDim);

            auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());
            fillConvWeight(convWVar->writeMap<float>(), D * 1 * K_conv);

            for (int step = 0; step < decodeSteps; ++step) {
                const int L = 1;
                auto qkvVar = _Input({B, D, L}, NCHW, halide_type_of<float>());
                auto gateVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
                auto betaVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());

                fillDeterministic(qkvVar->writeMap<float>(), B * D * L, 0.1f, 0.05f * step);
                fillGate(gateVar->writeMap<float>(), B * L * numVHeads);
                fillBeta(betaVar->writeMap<float>(), B * L * numVHeads);

                auto expected = naive.forward(qkvVar->readMap<float>(), gateVar->readMap<float>(),
                                              betaVar->readMap<float>(), convWVar->readMap<float>(), B, L, D, K_conv,
                                              numKHeads, numVHeads, headKDim, headVDim, true);

                auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
                if (outputs.empty()) {
                    MNN_PRINT("Error: Decode GQA step %d returned empty output\n", step);
                    return false;
                }
                const float* resultPtr = outputs[0]->readMap<float>();
                const int outSize = B * L * numVHeads * headVDim;

                for (int i = 0; i < outSize; ++i) {
                    float diff = fabs(resultPtr[i] - expected[i]);
                    if (!std::isfinite(diff) || diff > tolerance) {
                        MNN_PRINT("Decode GQA step %d FAILED at index %d: expected %.6f, got %.6f\n", step, i,
                                  expected[i], resultPtr[i]);
                        return false;
                    }
                }
            }
            MNN_PRINT("LinearAttention Decode GQA (H_k=%d, H_v=%d, %d steps) PASSED\n", numKHeads, numVHeads,
                      decodeSteps);
        }

        // ─── Test 5: Decode with larger head dimensions ───
        {
            const int B = 1, numKHeads = 1, numVHeads = 1;
            const int headKDim = 16, headVDim = 16, K_conv = 4;
            const int key_dim = numKHeads * headKDim;
            const int val_dim = numVHeads * headVDim;
            const int D = 2 * key_dim + val_dim;
            const int decodeSteps = 3;

            auto module = _makeLinearAttentionModule(numKHeads, numVHeads, headKDim, headVDim, true);
            if (!module) {
                MNN_PRINT("Error: Failed to create module for decode large-dim test\n");
                return false;
            }

            NaiveLinearAttention naive;
            naive.init(B, D, K_conv, numVHeads, headKDim, headVDim);

            auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());
            fillConvWeight(convWVar->writeMap<float>(), D * 1 * K_conv);

            for (int step = 0; step < decodeSteps; ++step) {
                const int L = 1;
                auto qkvVar = _Input({B, D, L}, NCHW, halide_type_of<float>());
                auto gateVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
                auto betaVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());

                fillDeterministic(qkvVar->writeMap<float>(), B * D * L, 0.08f, 0.01f * step);
                fillGate(gateVar->writeMap<float>(), B * L * numVHeads);
                fillBeta(betaVar->writeMap<float>(), B * L * numVHeads);

                auto expected = naive.forward(qkvVar->readMap<float>(), gateVar->readMap<float>(),
                                              betaVar->readMap<float>(), convWVar->readMap<float>(), B, L, D, K_conv,
                                              numKHeads, numVHeads, headKDim, headVDim, true);

                auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
                if (outputs.empty()) {
                    MNN_PRINT("Error: Decode large-dim step %d returned empty output\n", step);
                    return false;
                }
                const float* resultPtr = outputs[0]->readMap<float>();
                const int outSize = B * L * numVHeads * headVDim;

                for (int i = 0; i < outSize; ++i) {
                    float diff = fabs(resultPtr[i] - expected[i]);
                    if (!std::isfinite(diff) || diff > tolerance) {
                        MNN_PRINT("Decode large-dim step %d FAILED at index %d: expected %.6f, got %.6f\n", step, i,
                                  expected[i], resultPtr[i]);
                        return false;
                    }
                }
            }
            MNN_PRINT("LinearAttention Decode large-dim (dk=%d, dv=%d, %d steps) PASSED\n", headKDim, headVDim,
                      decodeSteps);
        }

        // ─── Test 6: Decode with batch size > 1 ───
        {
            const int B = 3, numKHeads = 2, numVHeads = 2;
            const int headKDim = 4, headVDim = 4, K_conv = 4;
            const int key_dim = numKHeads * headKDim;
            const int val_dim = numVHeads * headVDim;
            const int D = 2 * key_dim + val_dim;
            const int decodeSteps = 4;

            auto module = _makeLinearAttentionModule(numKHeads, numVHeads, headKDim, headVDim, true);
            if (!module) {
                MNN_PRINT("Error: Failed to create module for decode batch test\n");
                return false;
            }

            NaiveLinearAttention naive;
            naive.init(B, D, K_conv, numVHeads, headKDim, headVDim);

            auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());
            fillConvWeight(convWVar->writeMap<float>(), D * 1 * K_conv);

            for (int step = 0; step < decodeSteps; ++step) {
                const int L = 1;
                auto qkvVar = _Input({B, D, L}, NCHW, halide_type_of<float>());
                auto gateVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
                auto betaVar = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());

                // Use different offsets per step so each batch element gets distinct data
                fillDeterministic(qkvVar->writeMap<float>(), B * D * L, 0.1f, 0.02f * step);
                fillGate(gateVar->writeMap<float>(), B * L * numVHeads);
                fillBeta(betaVar->writeMap<float>(), B * L * numVHeads);

                auto expected = naive.forward(qkvVar->readMap<float>(), gateVar->readMap<float>(),
                                              betaVar->readMap<float>(), convWVar->readMap<float>(), B, L, D, K_conv,
                                              numKHeads, numVHeads, headKDim, headVDim, true);

                auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
                if (outputs.empty()) {
                    MNN_PRINT("Error: Decode batch step %d returned empty output\n", step);
                    return false;
                }
                const float* resultPtr = outputs[0]->readMap<float>();
                const int outSize = B * L * numVHeads * headVDim;

                for (int i = 0; i < outSize; ++i) {
                    float diff = fabs(resultPtr[i] - expected[i]);
                    if (!std::isfinite(diff) || diff > tolerance) {
                        MNN_PRINT(
                            "Decode batch(B=%d) step %d FAILED at index %d: expected %.6f, got %.6f (diff=%.6f)\n", B,
                            step, i, expected[i], resultPtr[i], diff);
                        return false;
                    }
                }
            }
            MNN_PRINT("LinearAttention Decode batch (B=%d, %d steps) PASSED\n", B, decodeSteps);
        }

        // Qwen3.5 uses d_v=128 and a 6144-channel conv. Multiple C4 decode
        // steps exercise conv-state shifts across Metal threadgroup boundaries.
        {
            const int B = 1, numKHeads = 16, numVHeads = 16;
            const int headKDim = 128, headVDim = 128, K_conv = 4;
            const int key_dim = numKHeads * headKDim;
            const int val_dim = numVHeads * headVDim;
            const int D = 2 * key_dim + val_dim;
            const int L = 1;
            const int decodeSteps = 256;
            const float qwenTolerance = precision == MNN::BackendConfig::Precision_Low ? 0.015f : 0.002f;

            auto module = _makeLinearAttentionModule(numKHeads, numVHeads, headKDim, headVDim, true,
                                                     "gated_delta_rule", true);
            if (!module) {
                MNN_PRINT("Error: Failed to create Qwen3.5 LinearAttention module\n");
                return false;
            }

            auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());
            fillConvWeight(convWVar->writeMap<float>(), D * K_conv);

            NaiveLinearAttention naive;
            naive.init(B, D, K_conv, numVHeads, headKDim, headVDim);
            const float* convWeight = convWVar->readMap<float>();
            auto checkOutput = [&](const std::vector<VARP>& outputs, const std::vector<float>& expected,
                                   int tokenCount, int step) {
                if (outputs.empty()) {
                    MNN_PRINT("Error: Qwen3.5 LinearAttention step %d returned empty output\n", step);
                    return false;
                }
                const float* resultPtr = outputs[0]->readMap<float>();
                const int outputTokens = tokenCount * numVHeads;
                for (int token = 0; token < outputTokens; ++token) {
                    for (int d = 0; d < headVDim; ++d) {
                        int packedIndex = ((d / 4) * outputTokens + token) * 4 + d % 4;
                        int logicalIndex = token * headVDim + d;
                        float diff = fabs(resultPtr[packedIndex] - expected[logicalIndex]);
                        if (!std::isfinite(diff) || diff > qwenTolerance + 0.02f * fabs(expected[logicalIndex])) {
                            MNN_PRINT("Qwen3.5 C4 step %d FAILED at %d: expected %.6f, got %.6f (diff=%.6f)\n",
                                      step, logicalIndex, expected[logicalIndex], resultPtr[packedIndex], diff);
                            return false;
                        }
                    }
                }
                return true;
            };

            const int prefillLength = 14;
            std::vector<float> prefillQkv(B * D * prefillLength);
            std::vector<float> prefillGate(B * prefillLength * numVHeads);
            std::vector<float> prefillBeta(B * prefillLength * numVHeads);
            fillDeterministic(prefillQkv.data(), prefillQkv.size(), 0.08f, 0.01f);
            fillGate(prefillGate.data(), prefillGate.size());
            fillBeta(prefillBeta.data(), prefillBeta.size());
            auto prefillExpected = naive.forward(prefillQkv.data(), prefillGate.data(), prefillBeta.data(), convWeight,
                                                 B, prefillLength, D, K_conv, numKHeads, numVHeads, headKDim,
                                                 headVDim, true);
            auto prefillOutputs = module->onForward({makeC4TokenChannelInput(prefillQkv, prefillLength, D, true),
                                                     makeC4TokenChannelInput(prefillGate, prefillLength, numVHeads,
                                                                             false),
                                                     makeC4TokenChannelInput(prefillBeta, prefillLength, numVHeads,
                                                                             false),
                                                     convWVar});
            if (!checkOutput(prefillOutputs, prefillExpected, prefillLength, -1)) {
                return false;
            }

            for (int step = 0; step < decodeSteps; ++step) {
                std::vector<float> qkv(B * D * L);
                std::vector<float> gate(B * L * numVHeads);
                std::vector<float> beta(B * L * numVHeads);
                fillDeterministic(qkv.data(), qkv.size(), 0.08f, 0.01f * (step + 1));
                fillGate(gate.data(), gate.size());
                fillBeta(beta.data(), beta.size());

                auto expected = naive.forward(qkv.data(), gate.data(), beta.data(), convWeight, B, L, D, K_conv,
                                              numKHeads, numVHeads, headKDim, headVDim, true);
                auto qkvVar = makeC4TokenChannelInput(qkv, L, D, true);
                auto gateVar = makeC4TokenChannelInput(gate, L, numVHeads, false);
                auto betaVar = makeC4TokenChannelInput(beta, L, numVHeads, false);
                auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
                if (!checkOutput(outputs, expected, L, step)) {
                    return false;
                }
            }
            MNN_PRINT("LinearAttention Qwen3.5 C4 prefill(%d)+decode(%d) layout (H=%d, dv=%d) PASSED\n",
                      prefillLength, decodeSteps, numVHeads, headVDim);
        }

        return true;
    }
};

MNNTestSuiteRegister(LinearAttentionDecodeTest, "op/linear_attention_decode");

static std::shared_ptr<Module> _makeLinearAttentionModuleWithMeta(
    int numKHeads, int numVHeads, int headKDim, int headVDim, bool useL2Norm, const std::shared_ptr<MNN::ModuleContext>& context,
    const std::string& attnType = "gated_delta_rule", const std::string& prefixCacheDir = "") {
    auto qkv = _Input();
    auto gate = _Input();
    auto beta = _Input();
    auto convW = _Input();

    std::shared_ptr<MNN::OpT> op(new MNN::OpT);
    op->type = MNN::OpType_LinearAttention;
    op->main.type = MNN::OpParameter_LinearAttentionParam;
    op->main.value = new MNN::LinearAttentionParamT;
    auto* param = op->main.AsLinearAttentionParam();
    param->attn_type = attnType;
    param->num_k_heads = numKHeads;
    param->num_v_heads = numVHeads;
    param->head_k_dim = headKDim;
    param->head_v_dim = headVDim;
    param->use_qk_l2norm = useL2Norm;

    auto o = Variable::create(Expr::create(op.get(), {qkv, gate, beta, convW}));
    auto buffer = Variable::save({o});

    MNN::ScheduleConfig config;
    auto status = MNNTestSuite::get()->pStaus;
    config.type = (MNNForwardType)status.forwardType;
    MNN::BackendConfig bnConfig;
    bnConfig.memory = (MNN::BackendConfig::MemoryMode)status.memory;
    bnConfig.precision = (MNN::BackendConfig::PrecisionMode)status.precision;
    bnConfig.power = (MNN::BackendConfig::PowerMode)status.power;
    config.backendConfig = &bnConfig;
    config.numThread = 1;

    std::shared_ptr<Executor::RuntimeManager> rtmgr(Executor::RuntimeManager::createRuntimeManager(config));
    if (!rtmgr) {
        return nullptr;
    }
    if (!prefixCacheDir.empty()) {
        rtmgr->setExternalPath(prefixCacheDir, MNN::Interpreter::EXTERNAL_PATH_PREFIXCACHE_DIR);
    }
    std::shared_ptr<Module> m(rtmgr->getInside()->loadModule({}, {}, {(uint8_t*)buffer.data(), buffer.size()}, rtmgr, nullptr, context));
    return m;
}

class LinearAttentionPrefixReadSizeTest : public MNNTestCase {
    struct StateFiles {
        std::string name;
        std::string paths[2];
        bool owned[2] = {false, false};

        StateFiles(int L, bool shortConv) {
            name = "test_la_read_size_" + std::to_string(std::chrono::high_resolution_clock::now()
                                                           .time_since_epoch().count()) +
                   "_" + std::to_string(L) + (shortConv ? "_short" : "_gated");
            paths[0] = "./" + name + "_0.k";
            paths[1] = "./" + name + "_0.v";
        }
        ~StateFiles() {
            for (int i = 0; i < 2; ++i) {
                if (owned[i] && std::remove(paths[i].c_str()) != 0) {
                    MNN_ERROR("PrefixReadSize: failed to remove %s\n", paths[i].c_str());
                }
            }
        }
        bool write(int i, const std::vector<uint8_t>& bytes) {
            auto file = std::fopen(paths[i].c_str(), owned[i] ? "wb" : "wbx");
            if (!file) {
                MNN_ERROR("PrefixReadSize: cannot create %s\n", paths[i].c_str());
                return false;
            }
            owned[i] = true;
            const bool written = bytes.empty() || std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
            const bool closed = std::fclose(file) == 0;
            if (!written || !closed) {
                MNN_ERROR("PrefixReadSize: cannot write %s\n", paths[i].c_str());
            }
            return written && closed;
        }
        bool erase(int i) {
            if (owned[i] && std::remove(paths[i].c_str()) != 0) {
                MNN_ERROR("PrefixReadSize: cannot remove %s\n", paths[i].c_str());
                return false;
            }
            owned[i] = false;
            return true;
        }
    };

    bool runCase(int precision, int L, bool shortConv) {
        const char* attnType = shortConv ? "short_conv" : "gated_delta_rule";
        // B=2 keeps both state payloads aligned even with FP16 storage.
        const int B = 2, H = shortConv ? 1 : 2, dk = 4, dv = 4, K = 4;
        const int D = shortConv ? 3 * dv : H * (2 * dk + dv);
        const int convCount = B * (shortConv ? dv : D) * (K - 1);
        const int rnnCount = shortConv ? 0 : B * H * dk * dv;
        const int outSize = B * L * H * dv;
        // Metal stores float tensors in half except under Precision_High.
        const int bytesPerElement = precision == MNN::BackendConfig::Precision_High ? 4 : 2;
        const float tolerance = bytesPerElement == 2 ? 0.003f : 0.0001f;

        auto qkv = _Input({B, D, L}, NCHW, halide_type_of<float>());
        auto gate = _Input({B, L, H}, NCHW, halide_type_of<float>());
        auto beta = _Input({B, L, H}, NCHW, halide_type_of<float>());
        auto convW = _Input({shortConv ? dv : D, 1, K}, NCHW, halide_type_of<float>());
        fillDeterministic(qkv->writeMap<float>(), B * D * L, 0.1f, 0.15f);
        fillGate(gate->writeMap<float>(), B * L * H);
        fillBeta(beta->writeMap<float>(), B * L * H);
        fillConvWeight(convW->writeMap<float>(), (shortConv ? dv : D) * K);
        const std::vector<VARP> inputs = {qkv, gate, beta, convW};
        const float* q = qkv->readMap<float>();
        const float* g = gate->readMap<float>();
        const float* b = beta->readMap<float>();
        const float* w = convW->readMap<float>();

        // These values are exactly representable in both FP16 and FP32.
        auto stateValue = [](int i) { return i % 2 == 0 ? 0.25f : -0.5f; };
        auto payload = [&](int count, bool nonzero) {
            std::vector<uint8_t> bytes(count * bytesPerElement, 0);
            for (int i = 0; nonzero && i < count; ++i) {
                if (bytesPerElement == 2) {
                    const uint16_t half = i % 2 == 0 ? 0x3400 : 0xb800;
                    std::memcpy(bytes.data() + i * bytesPerElement, &half, sizeof(half));
                } else {
                    const float value = stateValue(i);
                    std::memcpy(bytes.data() + i * bytesPerElement, &value, sizeof(value));
                }
            }
            return bytes;
        };
        auto expected = [&](bool nonzero, std::vector<float>* continuation) {
            if (!shortConv) {
                NaiveLinearAttention naive;
                naive.init(B, D, K, H, dk, dv);
                if (nonzero) {
                    for (int i = 0; i < convCount; ++i) naive.convState[i] = stateValue(i);
                    // Metal stores [B,H,dv,dk], while the reference uses [B,H,dk,dv].
                    for (int head = 0; head < B * H; ++head) {
                        for (int key = 0; key < dk; ++key) {
                            for (int value = 0; value < dv; ++value) {
                                naive.rnnState[(head * dk + key) * dv + value] =
                                    stateValue((head * dv + value) * dk + key);
                            }
                        }
                    }
                }
                auto result = naive.forward(q, g, b, w, B, L, D, K, H, H, dk, dv, true);
                if (continuation) {
                    *continuation = naive.forward(q, g, b, w, B, L, D, K, H, H, dk, dv, true);
                }
                return result;
            }
            // short_conv: C * depthwise_conv(B * X), with no SiLU or RNN state.
            std::vector<float> result(outSize, 0.0f);
            for (int batch = 0; batch < B; ++batch) {
                for (int t = 0; t < L; ++t) {
                    for (int h = 0; h < dv; ++h) {
                        float sum = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            const int pos = t + k - (K - 1);
                            const float value = pos < 0
                                ? (nonzero ? stateValue((batch * dv + h) * (K - 1) + t + k) : 0.0f)
                                : q[(batch * D + h) * L + pos] * q[(batch * D + 2 * dv + h) * L + pos];
                            sum += value * w[h * K + k];
                        }
                        result[(batch * L + t) * dv + h] = q[(batch * D + dv + h) * L + t] * sum;
                    }
                }
            }
            return result;
        };
        std::vector<float> continuationExpected;
        const auto zeroExpected = expected(false, nullptr);
        const auto seededExpected = expected(true, &continuationExpected);
        float stateEffect = 0.0f;
        for (int i = 0; i < outSize; ++i) {
            stateEffect = std::max(stateEffect, std::fabs(seededExpected[i] - zeroExpected[i]));
        }
        if (stateEffect <= 10.0f * tolerance) {
            MNN_ERROR("PrefixReadSize: %s L=%d fixture does not distinguish loaded state\n", attnType, L);
            return false;
        }

        StateFiles files(L, shortConv);
        // Reserve both names so even the absent .v cannot collide with an existing file.
        if (!files.write(0, {}) || !files.write(1, {}) || (shortConv && !files.erase(1))) {
            return false;
        }
        auto meta = MNN::makeSequenceContext();
        auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
        sequence.layerCount = 1;
        sequence.prefixFileName = files.name;
        auto module = _makeLinearAttentionModuleWithMeta(H, H, dk, dv, true, meta, attnType, ".");
        if (!module) {
            MNN_ERROR("PrefixReadSize: cannot create %s module\n", attnType);
            return false;
        }
        auto checkForward = [&](const std::vector<float>& oracle, const char* phase) {
            auto outputs = module->onForward(inputs);
            if (outputs.size() != 1 || outputs[0].get() == nullptr || !outputs[0]->getInfo() ||
                outputs[0]->getInfo()->size != outSize) {
                MNN_ERROR("PrefixReadSize: %s L=%d %s returned invalid output\n", attnType, L, phase);
                return false;
            }
            const float* result = outputs[0]->readMap<float>(); // Wait for the state update, too.
            if (!result) {
                MNN_ERROR("PrefixReadSize: %s L=%d %s readMap failed\n", attnType, L, phase);
                return false;
            }
            for (int i = 0; i < outSize; ++i) {
                if (!std::isfinite(result[i]) || std::fabs(result[i] - oracle[i]) > tolerance) {
                    MNN_ERROR("PrefixReadSize: %s L=%d %s index=%d expected=%f got=%f\n",
                              attnType, L, phase, i, oracle[i], result[i]);
                    return false;
                }
            }
            return true;
        };
        auto requestRead = [&]() {
            // Load must preserve live state until all files validate, even during rollback.
            sequence.currentLength = L;
            sequence.erase(sequence.currentLength - (L), L);
            sequence.setAppend(L);
            sequence.layerIndex = 0;
            ++sequence.prefixSessionId;
            sequence.prefixAction = MNN::SequenceStatePolicy::PrefixAction::Load;
        };
        auto writeStates = [&](bool nonzero) {
            return files.write(0, payload(convCount, nonzero)) &&
                   (shortConv || files.write(1, payload(rnnCount, nonzero)));
        };

        // Reuse input objects and shapes so validation cannot depend on a resize.
        if (!checkForward(zeroExpected, "warmup")) {
            return false;
        }
        for (bool nonzero : {false, true}) {
            if (!writeStates(nonzero)) return false;
            for (int repeat = 0; repeat < 2; ++repeat) {
                requestRead();
                if (!checkForward(nonzero ? seededExpected : zeroExpected,
                                  nonzero ? "exact nonzero restore" : "exact zero restore")) {
                    return false;
                }
            }
        }

        const char* faults[] = {"short by 1", "long by 1", "empty", "missing"};
        for (int file = 0; file < (shortConv ? 1 : 2); ++file) {
            for (int fault = 0; fault < 4; ++fault) {
                // Continuing from nonzero state reveals any partial load or clearing on failure.
                if (!writeStates(true)) return false;
                requestRead();
                if (!checkForward(seededExpected, "seed before invalid read")) return false;
                // In particular, a bad .v must not copy this valid zero .k first.
                if (file == 1 && !files.write(0, payload(convCount, false))) return false;
                if (fault == 3) {
                    if (!files.erase(file)) return false;
                } else {
                    auto bad = payload(file == 0 ? convCount : rnnCount, false);
                    bad.resize(fault == 0 ? bad.size() - 1 : fault == 1 ? bad.size() + 1 : 0);
                    if (!files.write(file, bad)) return false;
                }
                requestRead();
                auto outputs = module->onForward(inputs);
                if (!outputs.empty()) {
                    if (outputs[0].get() != nullptr) (void)outputs[0]->readMap<float>();
                    MNN_ERROR("PrefixReadSize: %s L=%d .%c %s must return empty onForward\n",
                              attnType, L, file == 0 ? 'k' : 'v', faults[fault]);
                    return false;
                }
                if (!shortConv) {
                    sequence.prefixAction = MNN::SequenceStatePolicy::PrefixAction::None;
                    sequence.currentLength = L;
                    sequence.clearErases();
                    if (!checkForward(continuationExpected, "live state after failed read")) {
                        MNN_ERROR("PrefixReadSize: .%c %s modified live state\n",
                                  file == 0 ? 'k' : 'v', faults[fault]);
                        return false;
                    }
                }
            }
        }
        MNN_PRINT("LinearAttention PrefixReadSize %s L=%d storage=%d bytes PASSED\n", attnType, L, bytesPerElement);
        return true;
    }

public:
    bool run(int precision) override {
        if (MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_METAL) {
            MNN_PRINT("LinearAttention PrefixReadSize SKIP: Metal-only test\n");
            return true;
        }
        for (int L : {1, 4}) {
            if (!runCase(precision, L, false) || !runCase(precision, L, true)) return false;
        }
        return true;
    }
};
MNNTestSuiteRegister(LinearAttentionPrefixReadSizeTest, "op/linear_attention_prefix_read_size");

class LinearAttentionPrefixWriteTest : public MNNTestCase {
#ifdef __APPLE__
    struct StateFiles {
        std::string directory;
        bool blocked = false;

        StateFiles() {
            const char* tmp = std::getenv("TMPDIR");
            std::string pattern = std::string(tmp && tmp[0] == '/' ? tmp : "/tmp") + "/mnn_la_write_XXXXXX";
            std::vector<char> buffer(pattern.begin(), pattern.end());
            buffer.push_back('\0');
            if (::mkdtemp(buffer.data())) directory = buffer.data();
        }
        ~StateFiles() {
            if (directory.empty()) return;
            if (blocked) {
                ::unlink(path(".v/blocker").c_str());
                ::rmdir(path(".v").c_str());
            }
            // Only this test and its modules create entries in the exclusive directory.
            auto dir = ::opendir(directory.c_str());
            if (dir) {
                while (auto entry = ::readdir(dir)) {
                    if (!std::strcmp(entry->d_name, ".") || !std::strcmp(entry->d_name, "..")) continue;
                    if (std::remove((directory + "/" + entry->d_name).c_str()) != 0) {
                        MNN_ERROR("PrefixWrite: cannot clean %s/%s\n", directory.c_str(), entry->d_name);
                    }
                }
                ::closedir(dir);
            }
            if (::rmdir(directory.c_str()) != 0) {
                MNN_ERROR("PrefixWrite: cannot clean %s\n", directory.c_str());
            }
        }
        std::string path(const char* suffix) const { return directory + "/prefix_0" + suffix; }
        bool absent(const char* suffix) const {
            struct stat st;
            return ::lstat(path(suffix).c_str(), &st) != 0 && errno == ENOENT;
        }
        bool create(const char* suffix) const {
            const int fd = ::open(path(suffix).c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
            if (fd < 0) {
                MNN_ERROR("PrefixWrite: cannot create fixture %s\n", path(suffix).c_str());
                return false;
            }
            return ::close(fd) == 0;
        }
        bool blockValue() {
            if (::unlink(path(".v").c_str()) != 0 || ::mkdir(path(".v").c_str(), 0700) != 0) return false;
            blocked = true;
            return create(".v/blocker");
        }
        bool read(const char* suffix, size_t size, std::vector<uint8_t>& bytes) const {
            struct stat st;
            if (::lstat(path(suffix).c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
                st.st_size != static_cast<off_t>(size)) {
                MNN_ERROR("PrefixWrite: %s not ready with exactly %zu bytes\n", path(suffix).c_str(), size);
                return false;
            }
            auto file = std::fopen(path(suffix).c_str(), "rb");
            if (!file) return false;
            bytes.resize(size);
            const bool read = std::fread(bytes.data(), 1, size, file) == size &&
                              std::fgetc(file) == EOF && !std::ferror(file);
            const bool closed = std::fclose(file) == 0;
            return read && closed;
        }
    };

    bool runCase(int precision, int L, bool shortConv, bool failWrite = false) {
        const char* type = shortConv ? "short_conv" : "gated_delta_rule";
        const int B = 2, H = shortConv ? 1 : 2, dk = 4, dv = 4, K = 4, chunks = 3;
        const int D = shortConv ? 3 * dv : H * (2 * dk + dv);
        const int convDim = shortConv ? dv : D;
        const int elementBytes = precision == MNN::BackendConfig::Precision_High ? 4 : 2;
        const float tolerance = elementBytes == 2 ? 0.001f : 0.00001f;
        StateFiles files;
        if (files.directory.empty()) {
            MNN_ERROR("PrefixWrite: cannot create exclusive temporary directory\n");
            return false;
        }
        auto writeMeta = MNN::makeSequenceContext();
        auto& writeSequence = *writeMeta->get<MNN::SequenceStatePolicy>();
        auto referenceMeta = MNN::makeSequenceContext();
        auto& referenceSequence = *referenceMeta->get<MNN::SequenceStatePolicy>();
        auto readMeta = MNN::makeSequenceContext();
        auto& readSequence = *readMeta->get<MNN::SequenceStatePolicy>();
        auto emptyMeta = MNN::makeSequenceContext();
        auto& emptySequence = *emptyMeta->get<MNN::SequenceStatePolicy>();
        writeSequence.layerCount = readSequence.layerCount = 1;
        writeSequence.prefixFileName = readSequence.prefixFileName = "prefix";
        writeSequence.prefixAction = MNN::SequenceStatePolicy::PrefixAction::Save;
        writeSequence.prefixSessionId = readSequence.prefixSessionId = 1;
        auto makeModule = [&](const std::shared_ptr<MNN::ModuleContext>& meta) {
            auto module = _makeLinearAttentionModuleWithMeta(H, H, dk, dv, true, meta, type, files.directory);
            int backends[2] = {-1, -1};
            if (!module || !module->getInfo() || !module->getInfo()->runTimeManager ||
                !module->getInfo()->runTimeManager->getInfo(MNN::Interpreter::BACKENDS, backends) ||
                backends[0] != MNN_FORWARD_METAL) {
                MNN_ERROR("PrefixWrite: %s requires an available Metal runtime\n", type);
                module.reset();
            }
            return module;
        };
        auto writer = makeModule(writeMeta);
        auto reference = makeModule(referenceMeta);
        if (!writer || !reference) return false;
        auto weights = _Input({convDim, 1, K}, NCHW, halide_type_of<float>());
        fillConvWeight(weights->writeMap<float>(), convDim * K);
        auto makeInputs = [&](int length) {
            auto qkv = _Input({B, D, length}, NCHW, halide_type_of<float>());
            auto gate = _Input({B, length, H}, NCHW, halide_type_of<float>());
            auto beta = _Input({B, length, H}, NCHW, halide_type_of<float>());
            fillGate(gate->writeMap<float>(), B * length * H);
            fillBeta(beta->writeMap<float>(), B * length * H);
            return std::vector<VARP>{qkv, gate, beta, weights};
        };
        auto readOutput = [&](const std::vector<VARP>& outputs, int length, std::vector<float>& values) {
            const int size = B * length * H * dv;
            if (outputs.size() != 1 || !outputs[0].get() || !outputs[0]->getInfo() ||
                outputs[0]->getInfo()->size != size) {
                MNN_ERROR("PrefixWrite: %s L=%d invalid output\n", type, length);
                return false;
            }
            const float* data = outputs[0]->readMap<float>();
            if (!data) return false;
            values.assign(data, data + size);
            for (float value : values) {
                if (!std::isfinite(value)) return false;
            }
            return true;
        };
        auto compare = [&](const std::vector<float>& a, const std::vector<float>& b, const char* phase) {
            for (size_t i = 0; i < a.size(); ++i) {
                if (std::fabs(a[i] - b[i]) > tolerance) {
                    MNN_ERROR("PrefixWrite: %s L=%d %s index=%zu expected=%f got=%f\n",
                              type, L, phase, i, a[i], b[i]);
                    return false;
                }
            }
            return true;
        };
        using StateBytes = std::vector<std::vector<uint8_t>>;
        auto readState = [&](StateBytes& bytes) {
            bytes.resize(shortConv ? 1 : 2);
            return files.read(".k", B * convDim * (K - 1) * elementBytes, bytes[0]) &&
                   (shortConv ? files.absent(".v") : files.read(".v", B * H * dk * dv * elementBytes, bytes[1]));
        };
        auto unchanged = [&](const StateBytes& saved) {
            StateBytes current;
            if (!readState(current) || current != saved) {
                MNN_ERROR("PrefixWrite: %s L=%d published bytes changed after onForward\n", type, L);
                return false;
            }
            return true;
        };
        auto inputs = makeInputs(L);
        StateBytes saved;
        std::vector<float> actual, expected;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            // Reuse input objects and shapes, including consecutive L=1 Save calls.
            fillDeterministic(inputs[0]->writeMap<float>(), B * D * L, 0.08f, 0.2f + 0.17f * chunk);
            writeSequence.setAppend(L);
            referenceSequence.setAppend(L);
            if (failWrite && chunk == 1 && !files.blockValue()) return false;
            auto outputs = writer->onForward(inputs);
            if (failWrite && chunk == 1) {
                const bool rejected = outputs.empty() && files.absent(".k") && files.absent("_sync.k") &&
                                      files.absent("_sync.v");
                if (!outputs.empty()) readOutput(outputs, L, actual);
                if (!rejected) {
                    MNN_ERROR("PrefixWrite: failed later chunk left output or a usable stale prefix\n");
                }
                return rejected;
            }
            // No tensor access or GPU synchronization before inspecting the published files.
            StateBytes current;
            const bool ready = readState(current) && files.absent("_sync.k") && files.absent("_sync.v");
            const bool validOutput = readOutput(outputs, L, actual);
            if (!ready || !validOutput || !unchanged(current)) {
                MNN_ERROR("PrefixWrite: %s L=%d chunk=%d ready=%d output=%d layer=%d\n",
                          type, L, chunk, ready, validOutput, writeSequence.layerIndex);
                return false;
            }
            for (size_t i = 0; i < saved.size(); ++i) {
                if (saved[i] == current[i]) {
                    MNN_ERROR("PrefixWrite: %s L=%d chunk=%d retained stale state file %zu\n", type, L, chunk, i);
                    return false;
                }
            }
            saved = std::move(current);
            if (!readOutput(reference->onForward(inputs), L, expected) || !compare(expected, actual, "chunk")) {
                return false;
            }
            writeSequence.sync();
            referenceSequence.sync();
            // Seed old publication markers; each subsequent chunk must invalidate them.
            if (chunk + 1 < chunks && (!files.create("_sync.k") || (!shortConv && !files.create("_sync.v")))) {
                return false;
            }
        }
        auto query = makeInputs(1);
        fillDeterministic(query[0]->writeMap<float>(), B * D, 0.08f, 0.7f);
        writeSequence.prefixAction = MNN::SequenceStatePolicy::PrefixAction::None;
        writeSequence.setAppend(1);
        referenceSequence.setAppend(1);
        if (!readOutput(writer->onForward(query), 1, actual) || !unchanged(saved) ||
            !readOutput(reference->onForward(query), 1, expected) || !compare(expected, actual, "live query")) {
            return false;
        }
        readSequence.currentLength = chunks * L;
        readSequence.erase(0, readSequence.currentLength);
        readSequence.prefixLength = chunks * L;
        readSequence.setAppend(1);
        readSequence.prefixAction = MNN::SequenceStatePolicy::PrefixAction::Load;
        auto reader = makeModule(readMeta);
        if (!reader || !readOutput(reader->onForward(query), 1, actual) ||
            !compare(expected, actual, "restored query") || !unchanged(saved)) {
            return false;
        }
        emptySequence.setAppend(1);
        auto empty = makeModule(emptyMeta);
        if (!empty || !readOutput(empty->onForward(query), 1, actual)) return false;
        float stateEffect = 0.0f;
        for (size_t i = 0; i < actual.size(); ++i) {
            stateEffect = std::max(stateEffect, std::fabs(expected[i] - actual[i]));
        }
        if (stateEffect <= 4.0f * tolerance) {
            MNN_ERROR("PrefixWrite: %s L=%d query does not distinguish restored state\n", type, L);
            return false;
        }
        MNN_PRINT("LinearAttention PrefixWrite %s L=%d storage=%d bytes PASSED\n", type, L, elementBytes);
        return true;
    }
#endif

public:
    bool run(int precision) override {
#ifndef __APPLE__
        MNN_PRINT("LinearAttention PrefixWrite SKIP: Apple filesystem APIs required\n");
        return true;
#else
        if (MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_METAL) {
            MNN_PRINT("LinearAttention PrefixWrite SKIP: Metal-only test\n");
            return true;
        }
        for (int L : {1, 4}) {
            if (!runCase(precision, L, false) || !runCase(precision, L, true)) return false;
        }
        return runCase(precision, 4, false, true);
#endif
    }
};
MNNTestSuiteRegister(LinearAttentionPrefixWriteTest, "op/linear_attention_prefix_write");

#if defined(MNN_USE_RVV) && defined(__linux__)
class RvvPrefixWriteFailureTest : public MNNTestCase {
    struct CacheDirectory {
        char pattern[64] = "/tmp/mnn-rvv-prefix-XXXXXX";
        const char* path = ::mkdtemp(pattern);
        ~CacheDirectory() {
            if (!path) return;
            auto dir = ::opendir(path);
            if (!dir) return;
            while (auto entry = ::readdir(dir)) {
                if (entry->d_name[0] != '.') ::unlink((std::string(path) + "/" + entry->d_name).c_str());
            }
            ::closedir(dir);
            ::rmdir(path);
        }
    };

public:
    bool run(int) override {
        MNNTEST_CPU_ONLY();
        constexpr int dim = 16, channels = 3 * dim, length = 4;
        CacheDirectory directory;
        MNNTEST_ASSERT(directory.path != nullptr);
        auto qkv = _Input({1, channels, length}, NCHW, halide_type_of<float>());
        auto gate = _Input({1, length, 1}, NCHW, halide_type_of<float>());
        auto beta = _Input({1, length, 1}, NCHW, halide_type_of<float>());
        auto weight = _Input({channels, 1, 2}, NCHW, halide_type_of<float>());
        fillGate(gate->writeMap<float>(), length);
        fillBeta(beta->writeMap<float>(), length);
        fillConvWeight(weight->writeMap<float>(), channels * 2);
        using PrefixAction = MNN::SequenceStatePolicy::PrefixAction;
        auto forward = [&](PrefixAction action, float seed) -> std::vector<float> {
            auto meta = MNN::makeSequenceContext();
            auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
            sequence.layerCount = 1;
            sequence.prefixFileName = "prefix";
            sequence.prefixAction = action;
            sequence.setAppend(length);
            auto module = _makeLinearAttentionModuleWithMeta(1, 1, dim, dim, true, meta, "gated_delta_rule", directory.path);
            if (!module) return {};
            fillDeterministic(qkv->writeMap<float>(), channels * length, 0.1f, seed);
            auto result = module->onForward({qkv, gate, beta, weight});
            if (result.empty() || !result[0].get()) return {};
            auto ptr = result[0]->readMap<float>();
            if (!ptr) return {};
            return {ptr, ptr + length * dim};
        };
        MNNTEST_ASSERT(!forward(PrefixAction::Save, 0.1f).empty());
        const auto original = forward(PrefixAction::Load, 0.3f);
        MNNTEST_ASSERT(!original.empty());

        // The conv state is 192 bytes. The 1024-byte recurrent state must hit a short write.
        struct rlimit saved;
        MNNTEST_ASSERT(::getrlimit(RLIMIT_FSIZE, &saved) == 0 && saved.rlim_cur > 256);
        struct sigaction ignored = {}, previous;
        ignored.sa_handler = SIG_IGN;
        sigemptyset(&ignored.sa_mask);
        MNNTEST_ASSERT(::sigaction(SIGXFSZ, &ignored, &previous) == 0);
        auto limit = saved;
        limit.rlim_cur = 256;
        const bool limited = ::setrlimit(RLIMIT_FSIZE, &limit) == 0;
        const bool rejected = limited && forward(PrefixAction::Save, 0.8f).empty();
        const bool restored = ::setrlimit(RLIMIT_FSIZE, &saved) == 0;
        const bool resetSignal = ::sigaction(SIGXFSZ, &previous, nullptr) == 0;
        MNNTEST_ASSERT(restored && resetSignal && rejected);
        MNNTEST_ASSERT(forward(PrefixAction::Load, 0.3f) == original);
        const std::string base = std::string(directory.path) + "/prefix_0";
        const auto key = base + ".k", value = base + ".v", originalValue = base + ".first";
        MNNTEST_ASSERT(::link(value.c_str(), originalValue.c_str()) == 0);
        MNNTEST_ASSERT(!forward(PrefixAction::Save, 0.8f).empty());
        const auto updated = forward(PrefixAction::Load, 0.3f);
        MNNTEST_ASSERT(!updated.empty() && updated != original);

        // Readers must recover the same pair both before and after replacing the public value.
        MNNTEST_ASSERT(::rename(value.c_str(), (value + ".prev").c_str()) == 0);
        MNNTEST_ASSERT(forward(PrefixAction::Load, 0.3f) == updated);
        MNNTEST_ASSERT(::rename(key.c_str(), (key + ".prev").c_str()) == 0);
        MNNTEST_ASSERT(::rename(originalValue.c_str(), value.c_str()) == 0);
        MNNTEST_ASSERT(forward(PrefixAction::Load, 0.3f) == updated);
        MNNTEST_ASSERT(!forward(PrefixAction::Save, 0.1f).empty());
        MNNTEST_ASSERT(forward(PrefixAction::Load, 0.3f) == original);
        return true;
    }
};
MNNTestSuiteRegister(RvvPrefixWriteFailureTest, "op/linear_attention_rvv_prefix_write_failure");
#endif

class LinearAttentionSpecRejectionTest : public MNNTestCase {
    bool runCase(int precision, int accepted, int nextLength, bool nextVerify) {
        const int B = 1, H = 2, dk = 32, dv = 32, K = 4;
        const int D = H * (2 * dk + dv), prefillLength = 5, blockLength = 8;
        const bool fp32 = precision == MNN::BackendConfig::Precision_High;
        const float absoluteTolerance = fp32 ? 0.00002f : 0.0005f;
        const float relativeTolerance = fp32 ? 0.0002f : 0.005f;
        const int nextSpecBlock = nextVerify ? blockLength : 0;
        auto actualMeta = MNN::makeSequenceContext();
        auto& actualSequence = *actualMeta->get<MNN::SequenceStatePolicy>();
        auto referenceMeta = MNN::makeSequenceContext();
        auto& referenceSequence = *referenceMeta->get<MNN::SequenceStatePolicy>();
        auto freshMeta = MNN::makeSequenceContext();
        auto makeModule = [&](const std::shared_ptr<MNN::ModuleContext>& meta) {
            auto module = _makeLinearAttentionModuleWithMeta(H, H, dk, dv, true, meta);
            int backends[2] = {-1, -1};
            if (!module || !module->getInfo() || !module->getInfo()->runTimeManager ||
                !module->getInfo()->runTimeManager->getInfo(MNN::Interpreter::BACKENDS, backends) ||
                backends[0] != MNN_FORWARD_METAL) {
                MNN_ERROR("SpecRejection: requires an available Metal runtime\n");
                module.reset();
            }
            return module;
        };
        auto actual = makeModule(actualMeta);
        auto reference = makeModule(referenceMeta);
        auto fresh = makeModule(freshMeta);
        if (!actual || !reference || !fresh) return false;

        auto weights = _Input({D, 1, K}, NCHW, halide_type_of<float>());
        auto w = weights->writeMap<float>();
        for (int c = 0; c < D; ++c) {
            for (int k = 0; k < K; ++k) {
                w[c * K + k] = 0.125f * (k + 1);
            }
        }
        auto makeInputs = [&](int length, int phase) {
            auto qkv = _Input({B, D, length}, NCHW, halide_type_of<float>());
            auto gate = _Input({B, length, H}, NCHW, halide_type_of<float>());
            auto beta = _Input({B, length, H}, NCHW, halide_type_of<float>());
            auto q = qkv->writeMap<float>();
            auto g = gate->writeMap<float>();
            auto b = beta->writeMap<float>();
            // Positive, channel/token-dependent data produces appreciable conv and RNN history.
            for (int c = 0; c < D; ++c) {
                for (int t = 0; t < length; ++t) {
                    q[c * length + t] = 0.45f + 0.1f * phase + 0.04f * t +
                                        0.025f * ((3 * c + 7 * t + 11 * phase) % 19);
                }
            }
            for (int t = 0; t < length; ++t) {
                for (int h = 0; h < H; ++h) {
                    g[t * H + h] = -0.02f * (1 + (t + 2 * h + phase) % 4);
                    b[t * H + h] = 0.2f + 0.04f * ((3 * t + h + phase) % 5);
                }
            }
            return std::vector<VARP>{qkv, gate, beta, weights};
        };
        auto forward = [&](const std::shared_ptr<Module>& module, const std::shared_ptr<MNN::ModuleContext>& meta,
                           const std::vector<VARP>& inputs, int length, int verifyLength,
                           std::vector<float>& values, const char* phase) {
            auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
            sequence.setAppend(length);
            meta->get<MNN::RecurrentStatePolicy>()->verifyLength = verifyLength;
            auto outputs = module->onForward(inputs);
            const int size = B * length * H * dv;
            if (outputs.size() != 1 || !outputs[0].get() || !outputs[0]->getInfo() ||
                outputs[0]->getInfo()->size != size) {
                MNN_ERROR("SpecRejection: accepted=%d next=%d spec=%d %s invalid output\n",
                          accepted, nextLength, nextSpecBlock, phase);
                return false;
            }
            const float* data = outputs[0]->readMap<float>();
            if (!data) {
                MNN_ERROR("SpecRejection: %s readMap failed\n", phase);
                return false;
            }
            values.assign(data, data + size);
            // Match Llm::forwardVec, then DFlash: evaluate, sync the whole block, clear its tag.
            sequence.sync();
            meta->get<MNN::RecurrentStatePolicy>()->verifyLength = 0;
            for (int i = 0; i < size; ++i) {
                if (!std::isfinite(values[i])) {
                    MNN_ERROR("SpecRejection: accepted=%d next=%d spec=%d %s nonfinite index=%d\n",
                              accepted, nextLength, nextSpecBlock, phase, i);
                    return false;
                }
            }
            return true;
        };
        auto tolerance = [&](float expected) {
            return absoluteTolerance + relativeTolerance * std::fabs(expected);
        };
        auto compare = [&](const std::vector<float>& observed, const std::vector<float>& expected,
                           const char* phase) {
            if (observed.size() != expected.size()) return false;
            for (size_t i = 0; i < expected.size(); ++i) {
                if (std::fabs(observed[i] - expected[i]) > tolerance(expected[i])) {
                    MNN_ERROR("SpecRejection: accepted=%d remove=%d next=%d spec=%d %s index=%zu "
                              "expected=%.8f got=%.8f tolerance=%.8f\n",
                              accepted, blockLength - accepted, nextLength, nextSpecBlock, phase, i,
                              expected[i], observed[i], tolerance(expected[i]));
                    return false;
                }
            }
            return true;
        };

        std::vector<float> observed, expected, verifyOutput, freshOutput;
        const auto prefillInputs = makeInputs(prefillLength, 0);
        if (!forward(actual, actualMeta, prefillInputs, prefillLength, 0, observed, "actual prefill") ||
            !forward(reference, referenceMeta, prefillInputs, prefillLength, 0, expected, "reference prefill") ||
            !compare(observed, expected, "prefill")) return false;

        const auto verifyInputs = makeInputs(blockLength, 1);
        if (!forward(actual, actualMeta, verifyInputs, blockLength, blockLength, verifyOutput, "first verify")) {
            return false;
        }
        // previous includes all eight verified tokens; removing even all eight preserves the five-token prefill.
        if (actualSequence.currentLength != prefillLength + blockLength || actualMeta->get<MNN::RecurrentStatePolicy>()->verifyLength != 0) {
            return false;
        }
        // Both erases lie in the pending block, but are not a suffix. The
        // failed step must not disturb the pending state needed by the retry.
        actualSequence.erase(prefillLength, 1);
        actualSequence.erase(prefillLength + blockLength - 1, 1);
        actualSequence.setAppend(1);
        if (!actual->onForward(makeInputs(1, 3)).empty()) {
            MNN_ERROR("SpecRejection: sparse pending erase was not rejected\n");
            return false;
        }
        actualSequence.setActions({});
        actualSequence.erase(actualSequence.currentLength - (blockLength - accepted), blockLength - accepted);

        if (accepted > 0) {
            auto prefixQkv = _Input({B, D, accepted}, NCHW, halide_type_of<float>());
            auto prefixGate = _Input({B, accepted, H}, NCHW, halide_type_of<float>());
            auto prefixBeta = _Input({B, accepted, H}, NCHW, halide_type_of<float>());
            const auto sourceQkv = verifyInputs[0]->readMap<float>();
            auto targetQkv = prefixQkv->writeMap<float>();
            // QKV is channel-major: a flat prefix would splice different channels/tokens.
            for (int c = 0; c < B * D; ++c) {
                std::memcpy(targetQkv + c * accepted, sourceQkv + c * blockLength, accepted * sizeof(float));
            }
            // Gate/beta (and output) are token-major; B=1 makes their token prefixes contiguous.
            std::memcpy(prefixGate->writeMap<float>(), verifyInputs[1]->readMap<float>(), accepted * H * sizeof(float));
            std::memcpy(prefixBeta->writeMap<float>(), verifyInputs[2]->readMap<float>(), accepted * H * sizeof(float));
            if (!forward(reference, referenceMeta, {prefixQkv, prefixGate, prefixBeta, weights}, accepted, 0,
                         expected, "reference accepted prefix")) return false;
            std::vector<float> acceptedOutput(verifyOutput.begin(), verifyOutput.begin() + accepted * H * dv);
            if (!compare(acceptedOutput, expected, "accepted verify outputs")) return false;
        }
        if (referenceSequence.currentLength != prefillLength + accepted ||
            actualSequence.currentLength - actualSequence.totalErased() != referenceSequence.currentLength) {
            return false;
        }

        // L=4 forces a shape change; L=8 also covers same-shape verify continuation.
        const auto nextInputs = makeInputs(nextLength, 2);
        if (!forward(reference, referenceMeta, nextInputs, nextLength, 0, expected, "reference continuation") ||
            !forward(fresh, freshMeta, nextInputs, nextLength, 0, freshOutput, "fresh continuation")) return false;
        float historyEffect = 0.0f;
        for (size_t i = 0; i < expected.size(); ++i) {
            historyEffect = std::max(historyEffect, std::fabs(expected[i] - freshOutput[i]) / tolerance(expected[i]));
        }
        if (historyEffect <= 8.0f) {
            MNN_ERROR("SpecRejection: accepted=%d next=%d fixture cannot distinguish a state reset (%.3f tolerances)\n",
                      accepted, nextLength, historyEffect);
            return false;
        }
        if (!forward(actual, actualMeta, nextInputs, nextLength, nextSpecBlock, observed, "post-rejection") ||
            !compare(observed, expected, "post-rejection") ||
            actualSequence.currentLength != referenceSequence.currentLength || actualSequence.totalErased() != 0) return false;
        const auto queryInputs = makeInputs(1, 3);
        actualSequence.erase(actualSequence.currentLength - (nextVerify ? blockLength + 1 : 1), nextVerify ? blockLength + 1 : 1);
        actualSequence.setAppend(1);
        if (!actual->onForward(queryInputs).empty()) {
            MNN_ERROR("SpecRejection: rollback into committed history was not rejected\n");
            return false;
        }
        actualSequence.clearErases();
        if (!forward(actual, actualMeta, queryInputs, 1, 0, observed, "after invalid rollback") ||
            !forward(reference, referenceMeta, queryInputs, 1, 0, expected, "reference query") ||
            !compare(observed, expected, "after invalid rollback")) return false;
        MNN_PRINT("LinearAttention SpecRejection accepted=%d remove=%d next=%d spec=%d PASSED\n",
                  accepted, blockLength - accepted, nextLength, nextSpecBlock);
        return true;
    }

public:
    bool run(int precision) override {
        if (MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_METAL) {
            MNN_PRINT("LinearAttention SpecRejection SKIP: Metal-only test\n");
            return true;
        }
        for (int accepted : {8, 3, 0}) {
            if (!runCase(precision, accepted, 8, true) ||
                !runCase(precision, accepted, 4, false) ||
                !runCase(precision, accepted, 1, false)) return false;
        }
        return true;
    }
};
MNNTestSuiteRegister(LinearAttentionSpecRejectionTest, "op/linear_attention_spec_rejection");

// Linear-attention state folds every past token, so it cannot drop a span. A full rollback (remove == previous) must
// restart from zero state at any length, including a single decode-shaped token that may be replayed; a partial
// rollback (0 < remove < previous) must be rejected on every backend without touching the live state.
class LinearAttentionRollbackTest : public MNNTestCase {
public:
    LinearAttentionRollbackTest() = default;
    virtual ~LinearAttentionRollbackTest() = default;

    struct Step {
        int len;
        float scale;
        float offset;
        int previous;
        int remove;
        int keepTail; // retained suffix, or -1 for sparse erase
    };

    virtual bool run(int precision) {
        auto convW = _Input({kD, 1, kConv}, NCHW, halide_type_of<float>());
        fillConvWeight(convW->writeMap<float>(), kD * kConv);
        const Step x = {4, 0.07f, 0.0f, 0, 0};

        // Full rollback, then a prefill.
        if (!expectSame("full rollback prefill", convW, {x, {4, 0.05f, 0.1f, 4, 4}}, {{4, 0.05f, 0.1f, 0, 0}},
                        {{1, 0}})) {
            return false;
        }
        // Full rollback that lands on a single token after several decode steps, then one more decode.
        if (!expectSame("full rollback decode", convW,
                        {x, {1, 0.03f, 0.2f, 4, 0}, {1, 0.04f, -0.1f, 5, 0}, {1, 0.06f, 0.05f, 6, 0},
                         {1, 0.02f, 0.15f, 7, 0}, {1, 0.05f, -0.2f, 8, 8}, {1, 0.08f, 0.1f, 1, 0}},
                        {{1, 0.05f, -0.2f, 0, 0}, {1, 0.08f, 0.1f, 1, 0}}, {{5, 0}, {6, 1}})) {
            return false;
        }
        // Partial rollback, dropping either the newest tokens or the oldest ones while reserving the tail, is
        // rejected for both prefill and decode shapes; the continuation must see the state as it was before.
        for (int len : {4, 1}) {
            const bool prefill = len > 1;
            if (!expectSame(prefill ? "partial rollback prefill" : "partial rollback decode", convW,
                            {x, {len, 0.05f, 0.1f, 4, 2}, {len, 0.03f, -0.1f, 4, 0}}, {x, {len, 0.03f, -0.1f, 4, 0}},
                            {{2, 1}}, 1)) {
                return false;
            }
            if (!expectSame(prefill ? "head rollback prefill" : "head rollback decode", convW,
                            {x, {len, 0.05f, 0.1f, 4, 4, 2}, {len, 0.03f, -0.1f, 4, 0}},
                            {x, {len, 0.03f, -0.1f, 4, 0}}, {{2, 1}}, 1) ||
                !expectSame("sparse rollback", convW,
                            {x, {len, 0.05f, 0.1f, 4, 4, -1}, {len, 0.03f, -0.1f, 4, 0}},
                            {x, {len, 0.03f, -0.1f, 4, 0}}, {{2, 1}}, 1)) {
                return false;
            }
        }
        return true;
    }

private:
    static constexpr int kKHeads = 2, kVHeads = 2, kHeadDim = 4, kConv = 4;
    static constexpr int kD = 2 * kKHeads * kHeadDim + kVHeads * kHeadDim;

    // Runs steps on a fresh module; a rejected step leaves an empty output.
    static bool runSteps(VARP convW, const std::vector<Step>& steps, std::vector<std::vector<float>>& outs) {
        auto meta = MNN::makeSequenceContext();
        auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
        auto module = _makeLinearAttentionModuleWithMeta(kKHeads, kVHeads, kHeadDim, kHeadDim, true, meta);
        if (!module) {
            return false;
        }
        outs.clear();
        for (const auto& step : steps) {
            sequence.setActions({});
            sequence.currentLength = step.previous;
            const int eraseBegin = step.previous - step.remove;
            if (step.keepTail >= 0) {
                sequence.erase(eraseBegin, step.remove - step.keepTail);
            } else {
                // Same removed count as a two-row tail erase, but separated spans.
                sequence.erase(eraseBegin, 1);
                sequence.erase(step.previous - 1, 1);
            }
            sequence.append(step.len);
            auto qkv = _Input({1, kD, step.len}, NCHW, halide_type_of<float>());
            auto gate = _Input({1, step.len, kVHeads}, NCHW, halide_type_of<float>());
            auto beta = _Input({1, step.len, kVHeads}, NCHW, halide_type_of<float>());
            fillDeterministic(qkv->writeMap<float>(), kD * step.len, step.scale, step.offset);
            fillGate(gate->writeMap<float>(), step.len * kVHeads);
            fillBeta(beta->writeMap<float>(), step.len * kVHeads);
            auto outputs = module->onForward({qkv, gate, beta, convW});
            outs.emplace_back();
            if (!outputs.empty()) {
                const int size = step.len * kVHeads * kHeadDim;
                const float* p = outputs[0]->readMap<float>();
                outs.back().assign(p, p + size);
            }
        }
        return true;
    }

    // Compares (actual step, reference step) output pairs; rejectedStep is the one actual step that must fail.
    static bool expectSame(const char* name, VARP convW, const std::vector<Step>& actualSteps,
                           const std::vector<Step>& referenceSteps, const std::vector<std::pair<int, int>>& pairs,
                           int rejectedStep = -1) {
        std::vector<std::vector<float>> actual, reference;
        if (!runSteps(convW, actualSteps, actual) || !runSteps(convW, referenceSteps, reference)) {
            MNN_PRINT("RollbackTest[%s]: failed to create module\n", name);
            return false;
        }
        for (int i = 0; i < (int)actual.size(); ++i) {
            if (actual[i].empty() != (i == rejectedStep)) {
                MNN_PRINT("RollbackTest[%s]: step %d %s\n", name, i,
                          actual[i].empty() ? "was rejected" : "should have been rejected");
                return false;
            }
        }
        for (int i = 0; i < (int)reference.size(); ++i) {
            if (reference[i].empty()) {
                MNN_PRINT("RollbackTest[%s]: reference step %d was rejected\n", name, i);
                return false;
            }
        }
        for (const auto& pair : pairs) {
            const auto& a = actual[pair.first];
            const auto& r = reference[pair.second];
            for (size_t i = 0; i < a.size(); ++i) {
                if (!(fabsf(a[i] - r[i]) <= 0.001f)) {
                    MNN_PRINT("RollbackTest[%s]: step %d differs at %zu: %.6f vs %.6f\n", name, pair.first, i, a[i],
                              r[i]);
                    return false;
                }
            }
        }
        return true;
    }
};

MNNTestSuiteRegister(LinearAttentionRollbackTest, "op/linear_attention_rollback");

// ─── Chunked prefix-cache layerIndex drift test ───
//
// Background: prefix-cache file naming uses mSequence->layerIndex as a counter
// that each layer's onExecute advances by 1, wrapping mod layerCount. The
// counter is shared between LinearAttention and CPUKVCache (Full
// Attention). CPUKVCache advances it ONLY inside onAlloc, which fires
// on chunk 1 (when history is empty or fully erased); chunks 2..N go through
// onRealloc, which does NOT touch layerIndex.
//
// Before the fix, CPULinearAttention advanced layerIndex inside its
// Save/Load branches on EVERY chunk's onExecute. In hybrid
// models (attention_type="mix"), this caused LinearAttention's counter to
// drift past Full Attention's layer positions on chunks 2..N — LA would
// compute the wrong file index and overwrite Full Attention's prefix cache
// .k/.v files, corrupting their live mmap regions and triggering SIGBUS on
// subsequent FA access.
//
// The fix captures layerIndex ONCE per session (when previous == remove)
// into mStateCache->mPrefixLayerIndex; subsequent chunks reuse the cached
// value and do NOT touch mSequence->layerIndex. This mirrors CPUKVCache's
// once-per-session advancement semantics so the two co-exist correctly.
//
// This test exercises the layerIndex lifecycle directly on a single
// LinearAttention op (no FA dependency needed to expose the regression):
//   chunk 1 (previous == remove == 0): expect layerIndex to advance by 1.
//   chunk 2 (previous > 0, remove == 0): expect layerIndex UNCHANGED.
// A failure here means chunks 2..N would clobber some other layer's file.
class LinearAttentionChunkedLayerIndexTest : public MNNTestCase {
public:
    LinearAttentionChunkedLayerIndexTest() = default;
    virtual ~LinearAttentionChunkedLayerIndexTest() = default;

    virtual bool run(int precision) {
        const int B = 1, numKHeads = 2, numVHeads = 2;
        const int headKDim = 4, headVDim = 4, K_conv = 4;
        const int key_dim = numKHeads * headKDim;
        const int val_dim = numVHeads * headVDim;
        const int D = 2 * key_dim + val_dim;
        const int prefillLen = 4;
        // Only CPU (CPULinearAttention.cpp:594-603) and OpenCL
        // (LinearAttentionBufExecution.cpp:1042-1050) implement the linear-attention
        // prefix cache. MetalLinearAttention never persists LA state — it only reads
        // the Load flag to decide whether to keep the recurrent state — so it
        // has no layerIndex to capture or advance. Asserting the counter there would
        // report a missing feature as a wrong result.
        if (MNNTestSuite::get()->pStaus.forwardType == MNN_FORWARD_METAL) {
            return true;
        }
        // Starting layerIndex value chosen to be non-zero so we can
        // distinguish "no advance" from "reset to zero".
        const int kInitialLayerIndex = 5;
        const int kLayerNums = 24;

        // Shared conv weight across both chunks.
        auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());
        fillConvWeight(convWVar->writeMap<float>(), D * 1 * K_conv);

        // Simulate the meta state at the start of a chunked prefix-cache
        // write session:
        //   - prefixFileName + prefixAction=Save trigger the prefix-cache
        //     write branch in CPULinearAttention::onExecute.
        //   - layerIndex = 5 simulates this op being not-first in a multi-
        //     layer forward pass (previous layers' onExecute have already
        //     advanced the counter).
        //   - previous = 0, remove = 0 marks "first chunk" — the per-session
        //     capture-and-advance block should fire on this call only.
        auto meta = MNN::makeSequenceContext();
        auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
        sequence.prefixFileName = "test_chunked_layer_index";
        sequence.prefixAction = MNN::SequenceStatePolicy::PrefixAction::Save;
        sequence.layerIndex = kInitialLayerIndex;
        sequence.layerCount = kLayerNums;
        sequence.currentLength = 0;
        sequence.clearErases();

        auto module = _makeLinearAttentionModuleWithMeta(numKHeads, numVHeads, headKDim, headVDim, true, meta);
        if (!module) {
            MNN_PRINT("ChunkedLayerIndexTest: failed to create module\n");
            return false;
        }

        auto runChunk = [&](float seed_offset) -> bool {
            auto qkvVar = _Input({B, D, prefillLen}, NCHW, halide_type_of<float>());
            auto gateVar = _Input({B, prefillLen, numVHeads}, NCHW, halide_type_of<float>());
            auto betaVar = _Input({B, prefillLen, numVHeads}, NCHW, halide_type_of<float>());
            fillDeterministic(qkvVar->writeMap<float>(), B * D * prefillLen, 0.07f, seed_offset);
            fillGate(gateVar->writeMap<float>(), B * prefillLen * numVHeads);
            fillBeta(betaVar->writeMap<float>(), B * prefillLen * numVHeads);
            auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
            if (outputs.empty()) {
                return false;
            }
            // Force evaluation so onExecute (and its meta-state mutations) runs.
            (void)outputs[0]->readMap<float>();
            return true;
        };

        // ─── Chunk 1: should capture layerIndex=5 and advance to 6 ───
        if (!runChunk(0.0f)) {
            MNN_PRINT("ChunkedLayerIndexTest: chunk 1 forward failed\n");
            return false;
        }
        if (sequence.layerIndex != kInitialLayerIndex + 1) {
            MNN_PRINT(
                "ChunkedLayerIndexTest FAIL: after chunk 1, layerIndex = %d, "
                "expected %d (capture-and-advance must bump once on the first "
                "Save call of a session)\n",
                sequence.layerIndex, kInitialLayerIndex + 1);
            return false;
        }

        // ─── Between chunks: simulate the meta updates Llm performs ───
        //   sync() at end of forwardRaw: previous += add (= prefillLen), remove resets
        // layerIndex is intentionally NOT touched here — in real hybrid
        // models, FA layers' onRealloc on chunks 2..N also does NOT touch it.
        sequence.currentLength = prefillLen;
        sequence.clearErases();
        int layer_index_before_chunk2 = sequence.layerIndex;

        // ─── Chunk 2: must NOT re-advance layerIndex ───
        if (!runChunk(0.1f)) {
            MNN_PRINT("ChunkedLayerIndexTest: chunk 2 forward failed\n");
            return false;
        }
        if (sequence.layerIndex != layer_index_before_chunk2) {
            MNN_PRINT(
                "ChunkedLayerIndexTest FAIL: after chunk 2, layerIndex = %d, "
                "expected %d (chunks 2..N must reuse mStateCache->mPrefixLayerIndex "
                "without re-advancing mSequence->layerIndex — the drift was the "
                "root cause of LA overwriting FA's prefix cache files in hybrid "
                "models, manifesting as SIGBUS on subsequent FA mmap access)\n",
                sequence.layerIndex, layer_index_before_chunk2);
            return false;
        }

        // Cleanup: Save branch writes the per-layer prefix cache files
        // as a side effect. Default prefix cache dir relative to CWD is
        // "prefixcache/". Remove them so we don't leave artifacts behind.
        ::remove("prefixcache/test_chunked_layer_index_5.k");
        ::remove("prefixcache/test_chunked_layer_index_5.v");
        // (leave the empty prefixcache/ dir behind; harmless and cross-platform-friendly)

        MNN_PRINT("LinearAttention Chunked LayerIndex (per-session capture) PASSED\n");
        return true;
    }
};
MNNTestSuiteRegister(LinearAttentionChunkedLayerIndexTest, "op/linear_attention_chunked_layer_index");

// ─── Edge case: Save when previous != remove (capture must be skipped) ───
//
// The capture-and-advance block in CPULinearAttention::onExecute only fires
// when (prefixFileName set, prefixAction in {Save, Load}, previous ==
// remove). The `previous == remove` predicate identifies "first call of a
// fresh-or-fully-rolled-back session" (chunk 1 of a new write, or chunk 1
// after eraseHistory(0, previous)).
//
// If something triggers Save/Load outside that entry path
// (e.g. partial eraseHistory(begin>0, end) followed by a forced cache write
// while some history remains), the capture block is skipped and
// mStateCache->mPrefixLayerIndex stays at its initial sentinel -1.
//
// The Save branch then constructs a file path using -1 as the layer
// index, writing junk to "<dir>/<name>_-1.k". This corrupts the prefix cache
// directory layout — silent on success but reads as a phantom layer to any
// future Load pass.
//
// This test pins down the desired behavior on that mismatched-meta path:
//   (a) mSequence->layerIndex must NOT advance (consistent with all advancement
//       being moved into the capture block), and
//   (b) no junk "_-1.{k,v}" file should be created.
//
// Failure on (b) means production code needs either a fallback (use
// mSequence->layerIndex when mPrefixLayerIndex == -1) or an early-out guard
// inside the Save/Load branches. The test cleans up any junk
// it may have produced so subsequent runs are not affected by today's bug.
class LinearAttentionPendingWriteUnsyncedTest : public MNNTestCase {
public:
    LinearAttentionPendingWriteUnsyncedTest() = default;
    virtual ~LinearAttentionPendingWriteUnsyncedTest() = default;

    virtual bool run(int precision) {
        const int B = 1, numKHeads = 2, numVHeads = 2;
        const int headKDim = 4, headVDim = 4, K_conv = 4;
        const int key_dim = numKHeads * headKDim;
        const int val_dim = numVHeads * headVDim;
        const int D = 2 * key_dim + val_dim;
        const int prefillLen = 4;
        const int kInitialLayerIndex = 5;
        const int kLayerNums = 24;
        const std::string cacheName = "test_pending_write_unsynced";
        const std::string junkK = "prefixcache/" + cacheName + "_-1.k";
        const std::string junkV = "prefixcache/" + cacheName + "_-1.v";

        // Defensive: remove any pre-existing junk from a previous failing run
        // so we measure THIS run's behavior.
        ::remove(junkK.c_str());
        ::remove(junkV.c_str());

        auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());
        fillConvWeight(convWVar->writeMap<float>(), D * 1 * K_conv);

        // Construct meta where Save fires but the capture-and-advance
        // condition fails (previous != remove). 4/2 mimics a partial
        // eraseHistory(begin=2, end=4) followed by a forced cache write.
        auto meta = MNN::makeSequenceContext();
        auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
        sequence.prefixFileName = cacheName;
        sequence.prefixAction = MNN::SequenceStatePolicy::PrefixAction::Save;
        sequence.layerIndex = kInitialLayerIndex;
        sequence.layerCount = kLayerNums;
        sequence.currentLength = 4;
        sequence.erase(sequence.currentLength - (2), 2);

        auto module = _makeLinearAttentionModuleWithMeta(numKHeads, numVHeads, headKDim, headVDim, true, meta);
        if (!module) {
            MNN_PRINT("PendingWriteUnsyncedTest: failed to create module\n");
            return false;
        }

        auto qkvVar = _Input({B, D, prefillLen}, NCHW, halide_type_of<float>());
        auto gateVar = _Input({B, prefillLen, numVHeads}, NCHW, halide_type_of<float>());
        auto betaVar = _Input({B, prefillLen, numVHeads}, NCHW, halide_type_of<float>());
        fillDeterministic(qkvVar->writeMap<float>(), B * D * prefillLen, 0.07f, 0.0f);
        fillGate(gateVar->writeMap<float>(), B * prefillLen * numVHeads);
        fillBeta(betaVar->writeMap<float>(), B * prefillLen * numVHeads);

        auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
        if (!outputs.empty()) {
            MNN_PRINT("PendingWriteUnsyncedTest: partial rollback should have been rejected\n");
            return false;
        }

        // (a) layerIndex must NOT have advanced
        bool layerIndexOk = (sequence.layerIndex == kInitialLayerIndex);
        if (!layerIndexOk) {
            MNN_PRINT(
                "PendingWriteUnsyncedTest FAIL (a): layerIndex = %d, expected %d "
                "(capture-and-advance must not fire when previous != remove)\n",
                sequence.layerIndex, kInitialLayerIndex);
        }

        // (b) no junk "_-1.{k,v}" file should be written
        struct stat st;
        bool junkKExists = (::stat(junkK.c_str(), &st) == 0);
        bool junkVExists = (::stat(junkV.c_str(), &st) == 0);
        bool junkOk = !junkKExists && !junkVExists;
        if (!junkOk) {
            MNN_PRINT(
                "PendingWriteUnsyncedTest FAIL (b): junk files written at sentinel "
                "index -1: %s=%d %s=%d. Production code should either skip the disk "
                "write or fall back to mSequence->layerIndex when mPrefixLayerIndex is -1.\n",
                junkK.c_str(), (int)junkKExists, junkV.c_str(), (int)junkVExists);
        }

        // Cleanup regardless of pass/fail so subsequent runs start clean.
        ::remove(junkK.c_str());
        ::remove(junkV.c_str());

        bool ok = layerIndexOk && junkOk;
        if (ok) {
            MNN_PRINT("LinearAttention Save-Unsynced (no capture, no junk write) PASSED\n");
        }
        return ok;
    }
};
MNNTestSuiteRegister(LinearAttentionPendingWriteUnsyncedTest, "op/linear_attention_pending_write_unsynced");

// ─── gate_fold equivalence test ───
// With gate_fold the exporter stops emitting the gate/beta pre-computation as
// separate elementwise ops: inputs 1/2 then carry the raw a/b projections and the
// op itself applies
//   gate = gate_coef[h] * softplus(a + gate_bias[h])
//   beta = sigmoid(b)
// Shapes are identical either way, so a backend that ignores the flag produces
// silently wrong numbers. This drives one set of random a/b through both paths and
// requires them to agree, which isolates the fold arithmetic from the recurrence.
class LinearAttentionGateFoldTest : public MNNTestCase {
    static float softplus(float x) {
        return logf(1.0f + expf(x));
    }

    // Backends branch on (L, headKDim, headVDim):
    //   L == 1                  -> decode kernel
    //   L > 1 && dk != dv       -> sequential prefill
    //   L > 1 && dk == dv       -> chunked prefill (separate cumsum / attn kernels)
    // Every one of them reads gate/beta, so every one has to fold.
    bool runCase(const char* name, int numKHeads, int numVHeads, int headKDim, int headVDim, int L,
                 float tolerance) {
        const int B = 1;
        const int kernelSize = 4;
        const int keyDim = numKHeads * headKDim;
        const int valDim = numVHeads * headVDim;
        const int D = 2 * keyDim + valDim;
        const bool useL2Norm = true;
        const int gateCount = B * L * numVHeads;
        const int outSize = B * L * numVHeads * headVDim;

        std::vector<float> gateCoef(numVHeads), gateBias(numVHeads);
        for (int h = 0; h < numVHeads; ++h) {
            gateCoef[h] = -(0.5f + 0.25f * h); // -exp(A_log) is always negative
            gateBias[h] = -0.3f + 0.2f * h;
        }

        std::vector<float> qkv(B * D * L), rawA(gateCount), rawB(gateCount), convWeight(D * kernelSize);
        fillDeterministic(qkv.data(), (int)qkv.size(), 0.05f);
        fillConvWeight(convWeight.data(), (int)convWeight.size());
        for (int i = 0; i < gateCount; ++i) {
            rawA[i] = -0.4f + 0.15f * (i % 7);
            rawB[i] = -0.6f + 0.30f * (i % 5);
        }

        // Host-side fold: exactly the elementwise chain the exporter used to emit.
        std::vector<float> gate(gateCount), beta(gateCount);
        for (int t = 0; t < B * L; ++t) {
            for (int h = 0; h < numVHeads; ++h) {
                const int i = t * numVHeads + h;
                gate[i] = gateCoef[h] * softplus(rawA[i] + gateBias[h]);
                beta[i] = 1.0f / (1.0f + expf(-rawB[i]));
            }
        }

        auto runOnce = [&](bool fold, const std::vector<float>& coef, const std::vector<float>& bias,
                           const std::vector<float>& in1, const std::vector<float>& in2,
                           std::vector<float>& out) -> bool {
            // Buffer memory is what actually decides whether OpenCL picks up this op
            // (see run()); the flag here only covers the case where this module is
            // the one creating the runtime.
            auto module = _makeLinearAttentionModule(numKHeads, numVHeads, headKDim, headVDim, useL2Norm,
                                                     "gated_delta_rule", true, fold, coef, bias);
            if (!module) {
                return false;
            }
            auto qkvVar = _Input({B, D, L}, NCHW, halide_type_of<float>());
            auto in1Var = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
            auto in2Var = _Input({B, L, numVHeads}, NCHW, halide_type_of<float>());
            auto wVar = _Input({D, 1, kernelSize}, NCHW, halide_type_of<float>());
            ::memcpy(qkvVar->writeMap<float>(), qkv.data(), qkv.size() * sizeof(float));
            ::memcpy(in1Var->writeMap<float>(), in1.data(), in1.size() * sizeof(float));
            ::memcpy(in2Var->writeMap<float>(), in2.data(), in2.size() * sizeof(float));
            ::memcpy(wVar->writeMap<float>(), convWeight.data(), convWeight.size() * sizeof(float));
            auto outputs = module->onForward({qkvVar, in1Var, in2Var, wVar});
            if (outputs.empty()) {
                return false;
            }
            const float* p = outputs[0]->readMap<float>();
            if (p == nullptr) {
                return false;
            }
            out.assign(p, p + outSize);
            return true;
        };

        auto compare = [&](const char* label, const std::vector<float>& ref, const std::vector<float>& got) {
            for (int i = 0; i < outSize; ++i) {
                const float diff = fabs(ref[i] - got[i]);
                if (!std::isfinite(diff) || diff > tolerance) {
                    MNN_PRINT("GateFold %s [%s] FAILED at index %d: reference %.6f, got %.6f (diff=%.6f)\n",
                              name, label, i, ref[i], got[i], diff);
                    return false;
                }
            }
            return true;
        };

        std::vector<float> refOut, foldOut;
        if (!runOnce(false, gateCoef, gateBias, gate, beta, refOut)) {
            MNN_PRINT("GateFold %s: reference (fold off) forward failed\n", name);
            return false;
        }
        // Anchor the non-fold path against the host reference first. Without this the
        // fold/non-fold comparison below is self-referential: both runs share the same
        // backend, so a bug in the recurrence itself would cancel out and still pass.
        NaiveLinearAttention naive;
        naive.init(B, D, kernelSize, numVHeads, headKDim, headVDim);
        auto naiveOut = naive.forward(qkv.data(), gate.data(), beta.data(), convWeight.data(), B, L, D, kernelSize,
                                      numKHeads, numVHeads, headKDim, headVDim, useL2Norm);
        if (!compare("naive", naiveOut, refOut)) {
            return false;
        }
        if (!runOnce(true, gateCoef, gateBias, rawA, rawB, foldOut)) {
            MNN_PRINT("GateFold %s: folded forward failed\n", name);
            return false;
        }
        if (!compare("fold", refOut, foldOut)) {
            return false;
        }

        // gate_fold set but the constants are malformed. A folded graph has no gate
        // chain left, so there is nothing to fall back to: the op must refuse to run
        // rather than consume inputs 1/2 as if they were gate/beta.
        std::vector<float> shortCoef(gateCoef.begin(), gateCoef.end() - 1);
        std::vector<float> rejectedOut;
        if (runOnce(true, shortCoef, gateBias, gate, beta, rejectedOut)) {
            MNN_PRINT("GateFold %s: malformed gate_coef was accepted, expected rejection\n", name);
            return false;
        }

        MNN_PRINT("LinearAttention GateFold %s PASSED\n", name);
        return true;
    }

public:
    virtual ~LinearAttentionGateFoldTest() = default;

    virtual bool run(int precision) {
        const float tolerance = 0.001f;
        // The shared executor creates its OpenCL runtime before any test runs, and
        // RuntimeManager reuses that runtime without re-applying numThread, so the
        // per-module MNN_GPU_MEMORY_BUFFER request is dropped and the memory mode
        // stays AUTO (IMAGE on most GPUs). LinearAttention only registers a BUFFER
        // creator, so on OpenCL run under a private executor whose runtime really is
        // built in buffer mode; otherwise this silently exercises CPU.
        auto status = MNNTestSuite::get()->pStaus;
        std::shared_ptr<Executor> privateExe;
        std::shared_ptr<ExecutorScope> privateScope;
        if (status.forwardType == MNN_FORWARD_OPENCL) {
            MNN::BackendConfig bnConfig;
            bnConfig.memory    = (MNN::BackendConfig::MemoryMode)status.memory;
            bnConfig.precision = (MNN::BackendConfig::PrecisionMode)status.precision;
            bnConfig.power     = (MNN::BackendConfig::PowerMode)status.power;
            privateExe = Executor::newExecutor(MNN_FORWARD_OPENCL, bnConfig,
                                               MNN_GPU_MEMORY_BUFFER | MNN_GPU_TUNING_WIDE);
            privateScope.reset(new ExecutorScope(privateExe));
        }
        // L=20 on the chunked path spans two chunks, so the tail chunk is partly
        // padding — padding must contribute an exact 0 to the gate cumsum even though
        // fold(0) != 0.
        return runCase("decode", 2, 2, 4, 4, 1, tolerance) &&
               runCase("prefill-seq", 2, 2, 4, 8, 5, tolerance) &&
               runCase("prefill-chunked", 2, 2, 4, 4, 20, tolerance);
    }
};
MNNTestSuiteRegister(LinearAttentionGateFoldTest, "op/linear_attention_gate_fold");

// Metal stores fp16 for every precision except Precision_High; CPU only for
// Precision_Low. Tolerances must follow the storage actually in use.
static bool linearAttnRunsFp16() {
    auto status = MNNTestSuite::get()->pStaus;
    if (status.forwardType == MNN_FORWARD_METAL) {
        return status.precision != MNN::BackendConfig::Precision_High;
    }
    return status.precision == MNN::BackendConfig::Precision_Low;
}

// ─── Metal kernel-path coverage for the gated-delta-rule attention ───
//
// Path map of MetalLinearAttention::onEncode (B=1, L=seqLen):
//   L < 16        : fused decode kernels (fused_sg_tg when H<16 && L==1, else
//                   fused_sg_align, else fused_sg); conv fuses state_update at L==1
//   L >= 16       : dk==128 -> register-scan prefill (qkv_prep_sg + delta_rule_sg_v4)
//                   dk==64  -> register-scan prefill (qkv_prep_sg + delta_rule_sg_v2)
//                   L>=32 && dv%4==0 -> fused_chunk_sg (any other dk)
//                   else -> qkv_prep_sg + delta_rule_sg (generic)
//   verifyLength>0  : verify_fused_sg lazy path (covered by the spec-verify test below)
// Paths not reachable on M4-class devices (no tensor API) and therefore not
// cased here: chunk64 flash (tensor ops, M5+), flash_chunk_sgmm (dk==128 is
// shadowed by the sg_v4 scan), and the scalar fallbacks (devices without
// simdgroup reduce). Each case runs a prefill followed by decode steps so the
// persistent conv + recurrent state is exercised end to end; on CPU the same
// cases run through the decode / sequential-prefill kernels, so CI also guards
// the CPU backend.
class LinearAttentionMetalPathsTest : public MNNTestCase {
public:
    LinearAttentionMetalPathsTest() = default;
    virtual ~LinearAttentionMetalPathsTest() = default;

    bool runGatedCase(int numK, int numV, int dk, int dv, int prefillL, int decodeSteps, bool c4, const char* tag) {
        const int B = 1, K_conv = 4;
        const int keyDim = numK * dk, valDim = numV * dv;
        const int D = 2 * keyDim + valDim;
        const float tol = linearAttnRunsFp16() ? 0.02f : 0.002f;

        auto module = _makeLinearAttentionModule(numK, numV, dk, dv, true);
        if (!module) {
            MNN_PRINT("Error: failed to create module for %s\n", tag);
            return false;
        }
        NaiveLinearAttention naive;
        naive.init(B, D, K_conv, numV, dk, dv);

        auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());
        fillConvWeight(convWVar->writeMap<float>(), D * K_conv);

        auto runOne = [&](int L, int step, const char* phase) -> bool {
            std::vector<float> qkv(B * D * L), gate(B * L * numV), beta(B * L * numV);
            fillDeterministic(qkv.data(), (int)qkv.size(), 0.08f, 0.03f * step);
            fillGate(gate.data(), (int)gate.size());
            fillBeta(beta.data(), (int)beta.size());

            VARP qkvVar, gateVar, betaVar;
            if (c4) {
                qkvVar  = makeC4TokenChannelInput(qkv, L, D, true);
                gateVar = makeC4TokenChannelInput(gate, L, numV, false);
                betaVar = makeC4TokenChannelInput(beta, L, numV, false);
            } else {
                qkvVar = _Input({B, D, L}, NCHW, halide_type_of<float>());
                ::memcpy(qkvVar->writeMap<float>(), qkv.data(), qkv.size() * sizeof(float));
                qkvVar->unMap();
                gateVar = _Input({B, L, numV}, NCHW, halide_type_of<float>());
                ::memcpy(gateVar->writeMap<float>(), gate.data(), gate.size() * sizeof(float));
                gateVar->unMap();
                betaVar = _Input({B, L, numV}, NCHW, halide_type_of<float>());
                ::memcpy(betaVar->writeMap<float>(), beta.data(), beta.size() * sizeof(float));
                betaVar->unMap();
            }

            auto expected = naive.forward(qkv.data(), gate.data(), beta.data(), convWVar->readMap<float>(), B, L, D,
                                          K_conv, numK, numV, dk, dv, true);
            auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
            if (outputs.empty()) {
                MNN_PRINT("%s: %s returned empty output\n", tag, phase);
                return false;
            }
            const float* result = outputs[0]->readMap<float>();
            const int tokens = B * L * numV;
            for (int token = 0; token < tokens; ++token) {
                for (int d = 0; d < dv; ++d) {
                    int resultIdx = c4 ? (((d / 4) * tokens + token) * 4 + d % 4) : (token * dv + d);
                    float exp = expected[token * dv + d];
                    float diff = fabs(result[resultIdx] - exp);
                    if (!std::isfinite(diff) || diff > tol + 0.02f * fabs(exp)) {
                        MNN_PRINT("%s: %s mismatch at token=%d dim=%d: expected=%f actual=%f diff=%f\n", tag, phase,
                                  token, d, exp, result[resultIdx], diff);
                        return false;
                    }
                }
            }
            return true;
        };

        if (prefillL > 0 && !runOne(prefillL, 0, "prefill")) {
            return false;
        }
        for (int step = 1; step <= decodeSteps; ++step) {
            if (!runOne(1, step, "decode")) {
                return false;
            }
        }
        MNN_PRINT("LinearAttention %s PASSED\n", tag);
        return true;
    }

    virtual bool run(int precision) {
        bool ok = true;
        // Decode kernels: fused_sg_tg needs H<16 && L==1; fused_sg_align covers H>=16.
        ok &= runGatedCase(4, 8, 64, 64, 0, 5, false, "decode fused_sg_tg (H=8, dk=64)");
        ok &= runGatedCase(8, 16, 64, 64, 0, 4, false, "decode fused_sg_align (H=16, dk=64)");
        // 2 <= L < 16 rides the fused decode kernels with an internal L loop.
        ok &= runGatedCase(2, 2, 64, 64, 8, 3, false, "short prefill L=8 (fused multi-step)");
        // Register-scan prefill: dk==128 selects delta_rule_sg_v4, dk==64 sg_v2.
        ok &= runGatedCase(2, 4, 128, 64, 48, 2, false, "scan prefill sg_v4 (dk=128, L=48)");
        ok &= runGatedCase(4, 8, 64, 64, 48, 2, false, "scan prefill sg_v2 (dk=64, L=48)");
        // dk outside {64,128}: L<32 falls back to qkv_prep + delta_rule_sg, L>=32
        // (dv%4==0) to fused_chunk_sg.
        ok &= runGatedCase(2, 4, 96, 64, 20, 2, false, "fallback qkv_prep+delta_rule_sg (dk=96, L=20)");
        ok &= runGatedCase(2, 4, 96, 64, 192, 2, false, "fused_chunk_sg (dk=96, L=192)");
        // NC4HW4 input runs the same kernels through their C4 offset paths.
        ok &= runGatedCase(2, 4, 128, 64, 48, 2, true, "scan prefill sg_v4 C4 (dk=128, L=48)");
        ok &= runGatedCase(2, 4, 96, 64, 192, 2, true, "fused_chunk_sg C4 (dk=96, L=192)");
        return ok;
    }
};

MNNTestSuiteRegister(LinearAttentionMetalPathsTest, "op/linear_attention_metal_paths");

// ─── short_conv path coverage ───
//
// attn_type="short_conv": qkv [B, 3H, L] carries the b / c / x projections.
// Per (b, h): depthwise conv over b*x with NO SiLU, then y = c * conv_out.
// Persistent state [B, H, K-1] holds the last positions of b*x. The output is
// [B, L, 1, H] (num_v_heads=1, head_v_dim=H). Kernels: short_conv_nosilu +
// short_conv_state_update + short_conv_output on Metal; the same math on CPU.
struct NaiveShortConv {
    std::vector<float> state;  // [B, H, css]
    int B, H, css;

    void init(int batch, int hidden, int kernel) {
        B = batch;
        H = hidden;
        css = kernel - 1;
        state.assign(B * H * css, 0.0f);
    }

    float inputVal(const float* qkv, int b, int h, int pos, int L) const {
        return qkv[b * 3 * H * L + h * L + (pos - css)] * qkv[b * 3 * H * L + (2 * H + h) * L + (pos - css)];
    }

    // qkv [B, 3H, L], w [H, K]; returns [B, L, H]
    std::vector<float> forward(const float* qkv, const float* w, int L) {
        const int K = css + 1;
        std::vector<float> out(B * L * H, 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < H; ++h) {
                for (int l = 0; l < L; ++l) {
                    float sum = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        int pos = l + k;
                        float v = pos < css ? state[(b * H + h) * css + pos] : inputVal(qkv, b, h, pos, L);
                        sum += v * w[h * K + k];
                    }
                    out[(b * L + l) * H + h] = qkv[b * 3 * H * L + (H + h) * L + l] * sum;
                }
                // In-place shift, ascending i: reads state[L+i] (i < L+i) before it is written.
                for (int i = 0; i < css; ++i) {
                    int pos = L + i;
                    state[(b * H + h) * css + i] =
                        pos < css ? state[(b * H + h) * css + pos] : inputVal(qkv, b, h, pos, L);
                }
            }
        }
        return out;
    }
};

class LinearAttentionShortConvTest : public MNNTestCase {
public:
    LinearAttentionShortConvTest() = default;
    virtual ~LinearAttentionShortConvTest() = default;

    bool runShortConvCase(int H, int K, int prefillL, int decodeSteps, bool c4, const char* tag, int layers = 1) {
        const int B = 1, D = 3 * H;
        const float tol = linearAttnRunsFp16() ? 0.02f : 0.002f;

        auto module = _makeLinearAttentionModule(1, 1, H, H, false, "short_conv", false, false, {}, {}, 1, layers);
        if (!module) {
            MNN_PRINT("Error: failed to create module for %s\n", tag);
            return false;
        }
        NaiveShortConv naive;
        naive.init(B, H, K);

        auto convWVar = _Input({H, 1, K}, NCHW, halide_type_of<float>());
        fillConvWeight(convWVar->writeMap<float>(), H * K);

        auto runOne = [&](int L, int step, const char* phase) -> bool {
            std::vector<float> qkv(B * D * L), gate(B * L, 0.0f), beta(B * L, 0.0f);
            // Bounded and different every step, so a stale conv-state element shows up in the output.
            fillDeterministic(qkv.data(), (int)qkv.size(), 0.1f, 0.2f * ((step * 5) % 11 - 5));

            VARP qkvVar, gateVar, betaVar;
            if (c4) {
                qkvVar  = makeC4TokenChannelInput(qkv, L, D, true);
                gateVar = makeC4TokenChannelInput(gate, L, 1, false);
                betaVar = makeC4TokenChannelInput(beta, L, 1, false);
            } else {
                qkvVar = _Input({B, D, L}, NCHW, halide_type_of<float>());
                ::memcpy(qkvVar->writeMap<float>(), qkv.data(), qkv.size() * sizeof(float));
                qkvVar->unMap();
                gateVar = _Input({B, L, 1}, NCHW, halide_type_of<float>());
                ::memcpy(gateVar->writeMap<float>(), gate.data(), gate.size() * sizeof(float));
                gateVar->unMap();
                betaVar = _Input({B, L, 1}, NCHW, halide_type_of<float>());
                ::memcpy(betaVar->writeMap<float>(), beta.data(), beta.size() * sizeof(float));
                betaVar->unMap();
            }

            auto expected = naive.forward(qkv.data(), convWVar->readMap<float>(), L);
            auto outputs = module->onForward({qkvVar, gateVar, betaVar, convWVar});
            if ((int)outputs.size() != layers) {
                MNN_PRINT("%s: %s returned %d outputs\n", tag, phase, (int)outputs.size());
                return false;
            }
            const int tokens = B * L;
            for (int layer = 0; layer < layers; ++layer) {
                const float* result = outputs[layer]->readMap<float>();
                for (int token = 0; token < tokens; ++token) {
                    for (int h = 0; h < H; ++h) {
                        int resultIdx = c4 ? (((h / 4) * tokens + token) * 4 + h % 4) : (token * H + h);
                        float exp = expected[token * H + h];
                        float diff = fabs(result[resultIdx] - exp);
                        if (!std::isfinite(diff) || diff > tol + 0.02f * fabs(exp)) {
                            MNN_PRINT("%s: %s step %d layer %d mismatch at token=%d head=%d: expected=%f actual=%f\n",
                                      tag, phase, step, layer, token, h, exp, result[resultIdx]);
                            return false;
                        }
                    }
                }
            }
            return true;
        };

        if (prefillL > 0 && !runOne(prefillL, 0, "prefill")) {
            return false;
        }
        for (int step = 1; step <= decodeSteps; ++step) {
            if (!runOne(1, step, "decode")) {
                return false;
            }
        }
        MNN_PRINT("LinearAttention %s PASSED\n", tag);
        return true;
    }

    virtual bool run(int precision) {
        bool ok = true;
        ok &= runShortConvCase(8, 4, 5, 3, false, "short_conv (H=8, K=4)");
        ok &= runShortConvCase(8, 1, 3, 2, false, "short_conv (K=1, no state)");
        ok &= runShortConvCase(8, 4, 5, 2, true, "short_conv C4 (H=8, K=4)");
        // K=7 gives 6-element channel states that straddle SIMD-group and threadgroup boundaries, and 13 layers per
        // forward, as in LLM decode, make out-of-order execution of those groups likely. H stays at 1024 because
        // OpenCL sizes the program's __local arrays by head_k_dim (= H here), and 2048 would exceed 32 KB.
        ok &= runShortConvCase(1024, 7, 9, 512, true, "short_conv C4 (H=1024, K=7, 13 layers)", 13);
        return ok;
    }
};

MNNTestSuiteRegister(LinearAttentionShortConvTest, "op/linear_attention_short_conv");

// ─── Speculative-decode verify path (Metal-only) ───
//
// RecurrentStatePolicy::verifyLength tags a verify forward. MetalLinearAttention defers the
// recurrent-state update: the verify kernel replays the accepted prefix of the
// previous pending block (a suffix erase specifies the rejected rows), computes the
// new block against that state, and saves the new block as pending without
// persisting its effect. The next non-verify forward flushes the pending
// block's accepted prefix before running normally. CPU has no verifyLength
// support (its recurrent state cannot roll back), so this test is Metal-only.
struct NaiveSpecVerify {
    NaiveLinearAttention core;
    int B, D, K, numK, H, dk, dv;
    std::vector<float> pendRaw, pendK, pendV, pendGate, pendBeta;
    int pendLen = 0;

    void init(int batch, int convDim, int convKernel, int numKHeads, int numVHeads, int headK, int headV) {
        B = batch;
        D = convDim;
        K = convKernel;
        numK = numKHeads;
        H = numVHeads;
        dk = headK;
        dv = headV;
        core.init(batch, convDim, convKernel, numVHeads, headK, headV);
    }

    // Replay commitLen tokens of the pending block into conv + recurrent state
    // (Metal conv_commit + the verify kernel's replay prologue).
    void commitPending(int commitLen) {
        if (commitLen <= 0) {
            return;
        }
        const int css = K - 1;
        for (int b = 0; b < B; ++b) {
            for (int d = 0; d < D; ++d) {
                for (int i = 0; i < css; ++i) {
                    int pos = commitLen + i;
                    float v = pos < css ? core.convState[(b * D + d) * css + pos]
                                        : pendRaw[(b * D + d) * pendLen + (pos - css)];
                    core.convState[(b * D + d) * css + i] = v;
                }
            }
        }
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < H; ++h) {
                float* S = core.rnnState.data() + (b * H + h) * dk * dv;
                for (int t = 0; t < commitLen; ++t) {
                    float decay = expf(pendGate[(b * pendLen + t) * H + h]);
                    float beta = pendBeta[(b * pendLen + t) * H + h];
                    const float* k_t = pendK.data() + ((b * pendLen + t) * H + h) * dk;
                    const float* v_t = pendV.data() + ((b * pendLen + t) * H + h) * dv;
                    for (int i = 0; i < dk * dv; ++i) {
                        S[i] *= decay;
                    }
                    for (int j = 0; j < dv; ++j) {
                        float vPred = 0.0f;
                        for (int i = 0; i < dk; ++i) {
                            vPred += S[i * dv + j] * k_t[i];
                        }
                        float delta = beta * (v_t[j] - vPred);
                        for (int i = 0; i < dk; ++i) {
                            S[i * dv + j] += k_t[i] * delta;
                        }
                    }
                }
            }
        }
    }

    // Conv1D + SiLU over the current conv state, without updating it (lazy).
    std::vector<float> convOnly(const float* qkv, const float* convW, int L) {
        const int css = K - 1;
        std::vector<float> out(B * D * L, 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int d = 0; d < D; ++d) {
                for (int l = 0; l < L; ++l) {
                    float sum = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        int pos = l + k;
                        float v = pos < css ? core.convState[(b * D + d) * css + pos]
                                            : qkv[b * D * L + d * L + (pos - css)];
                        sum += v * convW[d * K + k];
                    }
                    float sig = 1.0f / (1.0f + expf(-sum));
                    out[(b * D + d) * L + l] = sum * sig;
                }
            }
        }
        return out;
    }

    // Lazy verify forward: commit the accepted prefix of the previous pending
    // block, compute the new block against the committed state, and save the
    // new block as pending without persisting its effect.
    std::vector<float> lazyForward(const float* qkv, const float* gate, const float* beta, const float* convW, int L,
                                   int commitLen) {
        commitPending(commitLen);

        const int gqa = (H > numK) ? (H / numK) : 1;
        const int keyDim = numK * dk;
        const float qScale = 1.0f / sqrtf((float)dk);
        const float eps = 1e-6f;

        std::vector<float> convOut = convOnly(qkv, convW, L);
        pendRaw.assign(qkv, qkv + B * D * L);
        pendK.assign(B * L * H * dk, 0.0f);
        pendV.assign(B * L * H * dv, 0.0f);
        pendGate.assign(gate, gate + B * L * H);
        pendBeta.assign(beta, beta + B * L * H);
        pendLen = L;

        std::vector<float> out(B * L * H * dv, 0.0f);
        std::vector<float> S = core.rnnState;  // work copy; committed state already persisted
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < L; ++t) {
                for (int h = 0; h < H; ++h) {
                    float* state = S.data() + (b * H + h) * dk * dv;
                    const int kh = h / gqa;

                    std::vector<float> q_t(dk), k_t(dk), v_t(dv);
                    for (int i = 0; i < dk; ++i) {
                        q_t[i] = convOut[(b * D + kh * dk + i) * L + t];
                        k_t[i] = convOut[(b * D + keyDim + kh * dk + i) * L + t];
                    }
                    for (int j = 0; j < dv; ++j) {
                        v_t[j] = convOut[(b * D + 2 * keyDim + h * dv + j) * L + t];
                    }
                    float invQ = qScale, invK = 1.0f;
                    {
                        float sqQ = 0.0f, sqK = 0.0f;
                        for (int i = 0; i < dk; ++i) {
                            sqQ += q_t[i] * q_t[i];
                            sqK += k_t[i] * k_t[i];
                        }
                        invQ = 1.0f / sqrtf(sqQ + eps) * qScale;
                        invK = 1.0f / sqrtf(sqK + eps);
                    }
                    for (int i = 0; i < dk; ++i) {
                        q_t[i] *= invQ;
                        k_t[i] *= invK;
                    }
                    // Pending save uses the post-norm k (the replay feeds it in as-is).
                    ::memcpy(pendK.data() + ((b * L + t) * H + h) * dk, k_t.data(), dk * sizeof(float));
                    ::memcpy(pendV.data() + ((b * L + t) * H + h) * dv, v_t.data(), dv * sizeof(float));

                    float decay = expf(gate[(b * L + t) * H + h]);
                    float betaT = beta[(b * L + t) * H + h];
                    for (int i = 0; i < dk * dv; ++i) {
                        state[i] *= decay;
                    }
                    std::vector<float> delta(dv);
                    for (int j = 0; j < dv; ++j) {
                        float vPred = 0.0f;
                        for (int i = 0; i < dk; ++i) {
                            vPred += state[i * dv + j] * k_t[i];
                        }
                        delta[j] = betaT * (v_t[j] - vPred);
                        for (int i = 0; i < dk; ++i) {
                            state[i * dv + j] += k_t[i] * delta[j];
                        }
                    }
                    for (int j = 0; j < dv; ++j) {
                        float o = 0.0f;
                        for (int i = 0; i < dk; ++i) {
                            o += state[i * dv + j] * q_t[i];
                        }
                        out[(b * L + t) * H * dv + h * dv + j] = o;
                    }
                }
            }
        }
        return out;
    }

    // Flush: commit the pending block's accepted prefix, then a normal forward.
    std::vector<float> flushForward(const float* qkv, const float* gate, const float* beta, const float* convW, int L,
                                    int commitLen) {
        commitPending(commitLen);
        pendLen = 0;
        return core.forward(qkv, gate, beta, convW, B, L, D, K, numK, H, dk, dv, true);
    }
};

class LinearAttentionSpecVerifyTest : public MNNTestCase {
public:
    LinearAttentionSpecVerifyTest() = default;
    virtual ~LinearAttentionSpecVerifyTest() = default;

    virtual bool run(int precision) {
        if ((MNNForwardType)MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_METAL) {
            MNN_PRINT("skip: LinearAttention spec-verify is Metal-only (CPU has no verifyLength support)\n");
            return true;
        }
        const int B = 1, numK = 4, numV = 8, dk = 64, dv = 64, K_conv = 4, verifyLength = 8;
        const int keyDim = numK * dk, valDim = numV * dv;
        const int D = 2 * keyDim + valDim;
        const float tol = linearAttnRunsFp16() ? 0.02f : 0.002f;

        auto meta = MNN::makeSequenceContext();
        auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
        auto module = _makeLinearAttentionModuleWithMeta(numK, numV, dk, dv, true, meta);
        if (!module) {
            MNN_PRINT("SpecVerifyTest: failed to create module\n");
            return false;
        }
        NaiveSpecVerify naive;
        naive.init(B, D, K_conv, numK, numV, dk, dv);

        auto convWVar = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());
        fillConvWeight(convWVar->writeMap<float>(), D * K_conv);

        int inputSeed = 0;
        auto makeInputs = [&](int L) {
            VARP qkvVar = _Input({B, D, L}, NCHW, halide_type_of<float>());
            VARP gateVar = _Input({B, L, numV}, NCHW, halide_type_of<float>());
            VARP betaVar = _Input({B, L, numV}, NCHW, halide_type_of<float>());
            fillDeterministic(qkvVar->writeMap<float>(), B * D * L, 0.08f, 0.03f * inputSeed);
            fillGate(gateVar->writeMap<float>(), B * L * numV);
            fillBeta(betaVar->writeMap<float>(), B * L * numV);
            inputSeed++;
            std::vector<float> qkv(B * D * L), gate(B * L * numV), beta(B * L * numV);
            ::memcpy(qkv.data(), qkvVar->readMap<float>(), qkv.size() * sizeof(float));
            ::memcpy(gate.data(), gateVar->readMap<float>(), gate.size() * sizeof(float));
            ::memcpy(beta.data(), betaVar->readMap<float>(), beta.size() * sizeof(float));
            return std::make_tuple(qkvVar, gateVar, betaVar, qkv, gate, beta);
        };

        // Compare each verify step with the naive deferred-state reference.
        auto verifyBlock = [&](const char* tag, int length, int remove, int expectedCommit) -> bool {
            meta->get<MNN::RecurrentStatePolicy>()->verifyLength = length;
            sequence.erase(sequence.currentLength - (remove), remove);
            sequence.setAppend(length);
            auto in = makeInputs(length);
            auto expected = naive.lazyForward(std::get<3>(in).data(), std::get<4>(in).data(), std::get<5>(in).data(),
                                             convWVar->readMap<float>(), length, expectedCommit);
            auto outputs = module->onForward({std::get<0>(in), std::get<1>(in), std::get<2>(in), convWVar});
            meta->get<MNN::RecurrentStatePolicy>()->verifyLength = 0;
            if (outputs.empty()) {
                MNN_PRINT("SpecVerifyTest: %s returned empty output\n", tag);
                return false;
            }
            const float* result = outputs[0]->readMap<float>();
            if (result == nullptr) {
                MNN_PRINT("SpecVerifyTest: %s logits unavailable\n", tag);
                return false;
            }
            const int outSize = B * length * numV * dv;
            for (int i = 0; i < outSize; ++i) {
                float diff = fabs(result[i] - expected[i]);
                if (!std::isfinite(diff) || diff > tol + 0.02f * fabs(expected[i])) {
                    MNN_PRINT("SpecVerifyTest: %s mismatch at index %d: expected=%f actual=%f diff=%f\n", tag, i,
                              expected[i], result[i], diff);
                    return false;
                }
            }
            return sequence.sync() == MNN::SequenceStateError::None;
        };
        // flush(tag, remove, expectedCommit): one ordinary decode forward that
        // must first flush the pending block's accepted prefix.
        auto flushBlock = [&](const char* tag, int remove, int expectedCommit) -> bool {
            meta->get<MNN::RecurrentStatePolicy>()->verifyLength = 0;
            sequence.erase(sequence.currentLength - (remove), remove);
            sequence.setAppend(1);
            auto in = makeInputs(1);
            auto expected = naive.flushForward(std::get<3>(in).data(), std::get<4>(in).data(), std::get<5>(in).data(),
                                              convWVar->readMap<float>(), 1, expectedCommit);
            auto outputs = module->onForward({std::get<0>(in), std::get<1>(in), std::get<2>(in), convWVar});
            if (outputs.empty()) {
                MNN_PRINT("SpecVerifyTest: %s returned empty output\n", tag);
                return false;
            }
            const float* result = outputs[0]->readMap<float>();
            if (result == nullptr) {
                MNN_PRINT("SpecVerifyTest: %s logits unavailable\n", tag);
                return false;
            }
            const int outSize = B * numV * dv;
            for (int i = 0; i < outSize; ++i) {
                float diff = fabs(result[i] - expected[i]);
                if (!std::isfinite(diff) || diff > tol + 0.02f * fabs(expected[i])) {
                    MNN_PRINT("SpecVerifyTest: %s mismatch at index %d: expected=%f actual=%f diff=%f\n", tag, i,
                              expected[i], result[i], diff);
                    return false;
                }
            }
            return sequence.sync() == MNN::SequenceStateError::None;
        };

        // Cycle 1: first verify block (nothing pending, commit 0), second verify
        // block commits the first block's accepted prefix (3 of 8), then a
        // decode flushes the rest of the second block's accepted prefix (3).
        sequence.currentLength = 0;
        sequence.clearErases();
        bool ok = verifyBlock("verify-A (no pending)", verifyLength, 0, 0);
        ok &= verifyBlock("verify-B (commit 3)", verifyLength, verifyLength - 3, 3);
        ok &= flushBlock("flush-C (commit 3)", verifyLength - 3, 3);
        // Cycle 2: full reject (remove == verifyLength -> commit 0).
        sequence.currentLength = 100;
        ok &= verifyBlock("verify-D (no pending)", verifyLength, 0, 0);
        ok &= verifyBlock("verify-E (full reject)", verifyLength, verifyLength, 0);
        ok &= flushBlock("flush-F (commit 0)", verifyLength, 0);
        // Cycle 3: full accept (remove == 0 -> commit all verifyLength tokens).
        sequence.currentLength = 100;
        ok &= verifyBlock("verify-G (no pending)", verifyLength, 0, 0);
        ok &= verifyBlock("verify-H (full accept)", verifyLength, 0, verifyLength);
        ok &= flushBlock("flush-I (commit all)", 0, verifyLength);

        // Current scratch capacities are 8 per slot. Grow the write slot while
        // the short block is live, then grow the other slot on a same-shape
        // verify. Shrinking must use the actual block stride, not capacity.
        ok &= verifyBlock("varlen-verify-short", 2, 0, 0);
        ok &= verifyBlock("varlen-verify-long (accept 1 of 2)", 11, 1, 1);
        ok &= verifyBlock("varlen-verify-long-same (accept 7 of 11)", 11, 4, 7);
        ok &= verifyBlock("varlen-verify-shrink (accept 6 of 11)", 3, 5, 6);
        ok &= flushBlock("varlen-flush (accept 2 of 3)", 1, 2);
        ok &= flushBlock("varlen-ordinary-decode", 0, 0);

        // Cycle 4: replay vs verifyLength=1 (seqLen stays 1, so mConvOut shape does not
        // change; replay must bail out when verifyLength > 0 or mPendingLen > 0).
        {
            auto meta1 = MNN::makeSequenceContext();
            auto& sequence1 = *meta1->get<MNN::SequenceStatePolicy>();
            auto mod1 = _makeLinearAttentionModuleWithMeta(numK, numV, dk, dv, true, meta1);
            if (!mod1) {
                MNN_PRINT("SpecVerifyTest: failed to create verifyLength=1 module\n");
                return false;
            }
            NaiveSpecVerify naive1;
            naive1.init(B, D, K_conv, numK, numV, dk, dv);
            auto runStep1 = [&](const char* tag, int sb, int rem, int expCommit, bool lazy) -> bool {
                meta1->get<MNN::RecurrentStatePolicy>()->verifyLength = sb;
                sequence1.erase(sequence1.currentLength - (rem), rem);
                sequence1.setAppend(1);
                auto in = makeInputs(1);
                auto expected = lazy
                    ? naive1.lazyForward(std::get<3>(in).data(), std::get<4>(in).data(), std::get<5>(in).data(),
                                         convWVar->readMap<float>(), 1, expCommit)
                    : naive1.flushForward(std::get<3>(in).data(), std::get<4>(in).data(), std::get<5>(in).data(),
                                          convWVar->readMap<float>(), 1, expCommit);
                auto outputs = mod1->onForward({std::get<0>(in), std::get<1>(in), std::get<2>(in), convWVar});
                meta1->get<MNN::RecurrentStatePolicy>()->verifyLength = 0;
                if (outputs.empty()) {
                    MNN_PRINT("SpecVerifyTest: %s empty\n", tag);
                    return false;
                }
                const float* result = outputs[0]->readMap<float>();
                for (int i = 0; i < B * numV * dv; ++i) {
                    float diff = fabs(result[i] - expected[i]);
                    if (!std::isfinite(diff) || diff > tol + 0.02f * fabs(expected[i])) {
                        MNN_PRINT("SpecVerifyTest: %s mismatch at %d: expected=%f actual=%f\n", tag, i, expected[i],
                                  result[i]);
                        return false;
                    }
                }
                sequence1.sync();
                return true;
            };
            sequence1.currentLength = 0;
            ok &= runStep1("sb1-decode-0", 0, 0, 0, false);
            sequence1.currentLength = 1;
            ok &= runStep1("sb1-decode-1 (record)", 0, 0, 0, false);
            sequence1.currentLength = 2;
            ok &= runStep1("sb1-verify (lazy L=1)", 1, 0, 0, true);
            sequence1.currentLength = 3;
            ok &= runStep1("sb1-flush (commit 1)", 0, 0, 1, false);
        }

        // Cycle 5: runtime gate/beta chain fold + verifyLength verify (tests that
        // encodeVerifyFused binds gateSrc/betaSrc rather than raw inputs[1]/inputs[2]).
        {
            auto metaFold = MNN::makeSequenceContext();
            auto& sequenceFold = *metaFold->get<MNN::SequenceStatePolicy>();
            const int foldBlock = 4;
            std::vector<float> gCoef(numV), gBias(numV);
            for (int h = 0; h < numV; ++h) {
                gCoef[h] = -(0.4f + 0.1f * h);
                gBias[h] = -0.3f + 0.15f * h;
            }
            auto qkvIn = _Input({B, D, 1}, NCHW, halide_type_of<float>());
            auto rawAIn = _Input({B, 1, numV}, NCHW, halide_type_of<float>());
            auto rawBIn = _Input({B, 1, numV}, NCHW, halide_type_of<float>());
            auto wIn = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());
            qkvIn->setName("qkv");
            rawAIn->setName("raw_a");
            rawBIn->setName("raw_b");
            wIn->setName("conv_w");
            auto biasConst = _Const(gBias.data(), {1, 1, numV}, NCHW);
            auto coefConst = _Const(gCoef.data(), {1, 1, numV}, NCHW);
            auto oneConst = _Scalar<float>(1.0f);
            auto gateExpr = _Multiply(coefConst, _Log(_Add(_Exp(_Add(rawAIn, biasConst)), oneConst)));
            auto betaExpr = _Sigmoid(rawBIn);
            std::unique_ptr<MNN::OpT> op(new MNN::OpT);
            op->type = MNN::OpType_LinearAttention;
            op->main.type = MNN::OpParameter_LinearAttentionParam;
            op->main.value = new MNN::LinearAttentionParamT;
            auto* lp = op->main.AsLinearAttentionParam();
            lp->attn_type = "gated_delta_rule";
            lp->num_k_heads = numK;
            lp->num_v_heads = numV;
            lp->head_k_dim = dk;
            lp->head_v_dim = dv;
            lp->use_qk_l2norm = true;
            auto outVar = Variable::create(Expr::create(op.get(), {qkvIn, gateExpr, betaExpr, wIn}));
            outVar->setName("out");
            auto buf = Variable::save({outVar});

            auto status = MNNTestSuite::get()->pStaus;
            MNN::ScheduleConfig sconfig;
            sconfig.type = (MNNForwardType)status.forwardType;
            sconfig.numThread = status.thread > 0 ? status.thread : 1;
            MNN::BackendConfig bconfig;
            bconfig.precision = (MNN::BackendConfig::PrecisionMode)status.precision;
            bconfig.memory = (MNN::BackendConfig::MemoryMode)status.memory;
            sconfig.backendConfig = &bconfig;
            std::shared_ptr<Executor::RuntimeManager> rtmgr(Executor::RuntimeManager::createRuntimeManager(sconfig));
            auto context = metaFold;
            Module::Config mconfig;
            mconfig.rearrange = true;
            std::shared_ptr<Module> modFold(
                rtmgr->getInside()->loadModule({"qkv", "raw_a", "raw_b", "conv_w"}, {"out"},
                    {(const uint8_t*)buf.data(), buf.size()}, rtmgr, &mconfig, context));
            if (!modFold) {
                MNN_PRINT("SpecVerifyTest: failed to load runtime-fold module\n");
                return false;
            }
            NaiveSpecVerify naiveFold;
            naiveFold.init(B, D, K_conv, numK, numV, dk, dv);
            auto runFoldStep = [&](const char* tag, int L, int sb, int rem, int expCommit, bool lazy) -> bool {
                context->get<MNN::RecurrentStatePolicy>()->verifyLength = sb;
                sequenceFold.erase(sequenceFold.currentLength - rem, rem);
                sequenceFold.setAppend(L);
                auto qv = _Input({B, D, L}, NCHW, halide_type_of<float>());
                auto av = _Input({B, L, numV}, NCHW, halide_type_of<float>());
                auto bv = _Input({B, L, numV}, NCHW, halide_type_of<float>());
                fillDeterministic(qv->writeMap<float>(), B * D * L, 0.08f, 0.03f * inputSeed);
                fillDeterministic(av->writeMap<float>(), B * L * numV, 0.5f, 0.05f * inputSeed);
                fillDeterministic(bv->writeMap<float>(), B * L * numV, 0.6f, -0.04f * inputSeed);
                inputSeed++;
                std::vector<float> qkv(B * D * L), gate(B * L * numV), beta(B * L * numV);
                ::memcpy(qkv.data(), qv->readMap<float>(), qkv.size() * sizeof(float));
                const float* ap = av->readMap<float>();
                const float* bp = bv->readMap<float>();
                for (int i = 0; i < B * L * numV; ++i) {
                    const int h = i % numV;
                    gate[i] = gCoef[h] * logf(1.0f + expf(ap[i] + gBias[h]));
                    beta[i] = 1.0f / (1.0f + expf(-bp[i]));
                }
                auto expected = lazy
                    ? naiveFold.lazyForward(qkv.data(), gate.data(), beta.data(), convWVar->readMap<float>(), L,
                                            expCommit)
                    : naiveFold.flushForward(qkv.data(), gate.data(), beta.data(), convWVar->readMap<float>(), L,
                                             expCommit);
                auto outputs = modFold->onForward({qv, av, bv, convWVar});
                context->get<MNN::RecurrentStatePolicy>()->verifyLength = 0;
                if (outputs.empty()) {
                    MNN_PRINT("SpecVerifyTest: %s empty\n", tag);
                    return false;
                }
                const float* result = outputs[0]->readMap<float>();
                for (int i = 0; i < B * L * numV * dv; ++i) {
                    float diff = fabs(result[i] - expected[i]);
                    if (!std::isfinite(diff) || diff > tol + 0.02f * fabs(expected[i])) {
                        MNN_PRINT("SpecVerifyTest: %s mismatch at %d: expected=%f actual=%f\n", tag, i, expected[i],
                                  result[i]);
                        return false;
                    }
                }
                // Commit this step's length and clear its actions before the next step.
                const auto error = sequenceFold.sync();
                if (error != MNN::SequenceStateError::None) {
                    MNN_PRINT("SpecVerifyTest: %s failed to sync KV actions: %d\n", tag, static_cast<int>(error));
                    return false;
                }
                return true;
            };
            ok &= runFoldStep("fold-verify-A", foldBlock, foldBlock, 0, 0, true);
            ok &= runFoldStep("fold-verify-B", foldBlock, foldBlock, 2, 2, true);
            ok &= runFoldStep("fold-flush-C", 1, 0, 1, 3, false);
        }

        if (ok) {
            MNN_PRINT("LinearAttention spec-verify (commit 3 / reject-all / accept-all / sb1 / runtime-fold) PASSED\n");
        }
        return ok;
    }
};

MNNTestSuiteRegister(LinearAttentionSpecVerifyTest, "op/linear_attention_spec_verify");

// Packed (C4) model-sized shapes: head dims >= 64 and channel counts that are multiples of 64, which is what
// the vector backends (e.g. Hexagon) accelerate -- the small-shape cases above never reach them. One prefill
// then several decode steps per module, so the conv / recurrent state carried between calls is checked too.
class LinearAttentionC4ModelShapeTest : public MNNTestCase {
    static std::vector<float> readC4(VARP out, int tokens, int channels) {
        std::vector<float> logical(tokens * channels);
        const float* p = out->readMap<float>();
        for (int t = 0; t < tokens; ++t) {
            for (int c = 0; c < channels; ++c) {
                logical[t * channels + c] = p[((c / 4) * tokens + t) * 4 + c % 4];
            }
        }
        return logical;
    }

    static bool compare(const char* name, int step, const std::vector<float>& ref, const std::vector<float>& got) {
        float maxRef = 0.0f;
        for (auto v : ref) {
            maxRef = std::max(maxRef, fabsf(v));
        }
        float maxError = 0;
        const float tol = std::max(0.02f, 0.02f * maxRef);
        for (size_t i = 0; i < ref.size(); ++i) {
            maxError = std::max(maxError, fabsf(ref[i] - got[i]));
            if (!(fabsf(ref[i] - got[i]) <= tol)) {
                MNN_PRINT("LinearAttention C4 %s step %d FAILED at %d: expected %f, got %f (tol %f)\n", name, step,
                          (int)i, ref[i], got[i], tol);
                return false;
            }
        }
        MNN_PRINT("LinearAttention C4 %s step %d max_abs=%g\n", name, step, maxError);
        return true;
    }

    // gated_delta_rule; steps[0] is the prefill length, the rest are decode steps (normally 1).
    bool runDelta(const char* name, int Hk, int Hv, int dk, int dv, int K, bool fold,
                  const std::vector<int>& steps, bool largeValues = false) {
        const int D = 2 * Hk * dk + Hv * dv;
        std::vector<float> coef(Hv), bias(Hv), convW(D * K);
        for (int h = 0; h < Hv; ++h) {
            coef[h] = -(0.3f + 0.1f * h);
            bias[h] = -0.5f + 0.25f * h;
        }
        fillConvWeight(convW.data(), (int)convW.size());
        auto module = _makeLinearAttentionModule(Hk, Hv, dk, dv, true, "gated_delta_rule", false, fold, coef, bias);
        if (!module) {
            return false;
        }
        NaiveLinearAttention naive;
        naive.init(1, D, K, Hv, dk, dv);
        int base = 0;
        for (size_t s = 0; s < steps.size(); ++s) {
            const int L = steps[s];
            std::vector<float> qkv(D * L), in1(L * Hv), in2(L * Hv), gate(L * Hv), beta(L * Hv);
            for (int i = 0; i < D * L; ++i) {
                qkv[i] = (float)(((i + base * 7) * 13 % 23) - 11) * 0.03f;
                if (largeValues && !s && i / L >= 2 * Hk * dk) {
                    // Keep the largest V input (0.33 * scale) representable in half storage.
                    qkv[i] *= linearAttnRunsFp16() ? 160000.f : 16000000.f;
                }
            }
            for (int i = 0; i < L * Hv; ++i) {
                const int h = i % Hv;
                in1[i] = -0.4f + 0.13f * ((i + base) % 7);
                in2[i] = -0.6f + 0.27f * ((i + base) % 5);
                gate[i] = fold ? coef[h] * logf(1.0f + expf(in1[i] + bias[h])) : -0.05f * (1 + (i + base) % 5);
                beta[i] = fold ? 1.0f / (1.0f + expf(-in2[i])) : 0.1f * (1 + (i + base) % 9);
            }
            if (!fold) {
                in1 = gate;
                in2 = beta;
            }
            auto expected =
                naive.forward(qkv.data(), gate.data(), beta.data(), convW.data(), 1, L, D, K, Hk, Hv, dk, dv, true);
            auto wVar = _Input({D, 1, K}, NCHW, halide_type_of<float>());
            ::memcpy(wVar->writeMap<float>(), convW.data(), convW.size() * sizeof(float));
            auto outputs =
                module->onForward({makeC4TokenChannelInput(qkv, L, D, true), makeC4TokenChannelInput(in1, L, Hv, false),
                                   makeC4TokenChannelInput(in2, L, Hv, false), wVar});
            if (outputs.empty() || !compare(name, (int)s, expected, readC4(outputs[0], L * Hv, dv))) {
                return false;
            }
            base += L;
        }
        return true;
    }

    // short_conv: qkv channels are [B | C | x]; y = C * conv1d(B * x) with the same causal state.
    bool runShortConv(const char* name, int H, int K, const std::vector<int>& steps) {
        const int D = 3 * H;
        std::vector<float> convW(H * K), state(H * (K - 1), 0.0f);
        fillConvWeight(convW.data(), (int)convW.size());
        auto module = _makeLinearAttentionModule(1, 1, H, H, false, "short_conv", true);
        if (!module) {
            return false;
        }
        int base = 0;
        for (size_t s = 0; s < steps.size(); ++s) {
            const int L = steps[s];
            std::vector<float> qkv(D * L), expected(L * H), unused(L, 0.0f);
            for (int i = 0; i < D * L; ++i) {
                qkv[i] = (float)(((i + base * 5) * 11 % 19) - 9) * 0.05f;
            }
            for (int h = 0; h < H; ++h) {
                std::vector<float> seq(state.begin() + h * (K - 1), state.begin() + (h + 1) * (K - 1));
                for (int l = 0; l < L; ++l) {
                    seq.push_back(qkv[h * L + l] * qkv[(2 * H + h) * L + l]);
                }
                for (int l = 0; l < L; ++l) {
                    float sum = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        sum += seq[l + k] * convW[h * K + k];
                    }
                    expected[l * H + h] = qkv[(H + h) * L + l] * sum;
                }
                for (int k = 0; k < K - 1; ++k) {
                    state[h * (K - 1) + k] = seq[L + k];
                }
            }
            auto wVar = _Input({H, 1, K}, NCHW, halide_type_of<float>());
            ::memcpy(wVar->writeMap<float>(), convW.data(), convW.size() * sizeof(float));
            auto outputs = module->onForward({makeC4TokenChannelInput(qkv, L, D, true),
                                              makeC4TokenChannelInput(unused, L, 1, false),
                                              makeC4TokenChannelInput(unused, L, 1, false), wVar});
            if (outputs.empty() || !compare(name, (int)s, expected, readC4(outputs[0], L, H))) {
                return false;
            }
            base += L;
        }
        return true;
    }

public:
    virtual ~LinearAttentionC4ModelShapeTest() = default;
    virtual bool run(int precision) {
        // Every case runs so one failure does not hide the others.
        bool ok = runShortConv("short-conv", 128, 3, {11, 1, 1});
        // LFM2/LFM3 hidden size: OpenCL must build short_conv without the head_k_dim-sized local arrays.
        ok = runShortConv("short-conv-h2048", 2048, 3, {11, 1, 1}) && ok;
        ok = runDelta("gdr-decode-first", 1, 2, 64, 128, 4, true, {1, 1}) && ok;
        ok = runDelta("gdr-c4-channel-tail", 1, 1, 5, 7, 4, false, {19, 1, 1}) && ok;
        ok = runDelta("gdr-gqa", 2, 4, 128, 64, 4, false, {9, 1, 1, 1}) && ok;
        ok = runDelta("gdr-chunk-gqa", 2, 4, 128, 128, 4, false, {65, 1, 1}) && ok;
        ok = runDelta("gdr-large-v", 1, 2, 128, 128, 4, false, {65, 1, 1}, true) && ok;
        ok = runDelta("gdr-fold", 2, 2, 128, 128, 4, true, {37, 1, 1}) && ok;
        // Qwen3.5-0.8B linear-attention layer shape.
        ok = runDelta("gdr-qwen35", 16, 16, 128, 128, 4, true, {518, 1, 1, 1}) && ok;
        return ok;
    }
};
MNNTestSuiteRegister(LinearAttentionC4ModelShapeTest, "op/linear_attention_c4_model_shape");

// CPU prefill splits heads across threads; every other case here runs one thread. Output must not depend on the
// thread count, including uneven splits, GQA, more threads than heads, batch 2, and state carried into a 2nd call.
class LinearAttentionPrefillThreadsTest : public MNNTestCase {
    struct Case {
        int B, numK, numV, dk, dv, L, threads;
    };
    // Runs two prefill calls (L, then 5) on one module and returns both outputs back to back.
    static std::vector<float> runModule(const Case& c, int threads, int precision) {
        const int K = 4;
        const int D = 2 * c.numK * c.dk + c.numV * c.dv;
        MNN::BackendConfig bnConfig;
        bnConfig.precision = (MNN::BackendConfig::PrecisionMode)precision;
        // The shared executor keeps its first thread count; a private one makes `threads` real.
        auto exe = Executor::newExecutor(MNN_FORWARD_CPU, bnConfig, threads);
        ExecutorScope scope(exe);
        auto module = _makeLinearAttentionModule(c.numK, c.numV, c.dk, c.dv, true, "gated_delta_rule", false, false,
                                                 std::vector<float>(), std::vector<float>(), threads);
        std::vector<float> result;
        if (!module) {
            return result;
        }
        const int lens[2] = {c.L, 5};
        for (int step = 0; step < 2; ++step) {
            const int L = lens[step];
            auto qkv   = _Input({c.B, D, L}, NCHW, halide_type_of<float>());
            auto gate  = _Input({c.B, L, c.numV}, NCHW, halide_type_of<float>());
            auto beta  = _Input({c.B, L, c.numV}, NCHW, halide_type_of<float>());
            auto convW = _Input({D, 1, K}, NCHW, halide_type_of<float>());
            fillDeterministic(qkv->writeMap<float>(), c.B * D * L, 0.1f, 0.01f * step);
            fillGate(gate->writeMap<float>(), c.B * L * c.numV);
            fillBeta(beta->writeMap<float>(), c.B * L * c.numV);
            fillConvWeight(convW->writeMap<float>(), D * K);
            auto outputs = module->onForward({qkv, gate, beta, convW});
            if (outputs.empty()) {
                return std::vector<float>();
            }
            const int size = c.B * L * c.numV * c.dv;
            const float* ptr = outputs[0]->readMap<float>();
            result.insert(result.end(), ptr, ptr + size);
        }
        return result;
    }

public:
    virtual ~LinearAttentionPrefillThreadsTest() = default;
    virtual bool run(int precision) {
        if (MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_CPU) {
            return true;
        }
        const Case cases[] = {
            {1, 6, 6, 32, 32, 40, 4},  // 6 heads over 4 threads
            {1, 2, 6, 32, 32, 40, 4},  // GQA
            {1, 3, 3, 16, 16, 9, 8},   // more threads than heads
            {2, 4, 4, 16, 16, 17, 3},  // batch 2
        };
        for (int i = 0; i < (int)(sizeof(cases) / sizeof(cases[0])); ++i) {
            const Case& c = cases[i];
            auto ref = runModule(c, 1, precision);
            auto got = runModule(c, c.threads, precision);
            if (ref.empty() || ref.size() != got.size()) {
                MNN_PRINT("PrefillThreads case %d: empty or size mismatch (%d vs %d)\n", i, (int)ref.size(),
                          (int)got.size());
                return false;
            }
            if (::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
                float maxDiff = 0.0f;
                for (size_t j = 0; j < ref.size(); ++j) {
                    maxDiff = ALIMAX(maxDiff, fabsf(ref[j] - got[j]));
                }
                MNN_PRINT("PrefillThreads case %d (%d threads): output differs from 1 thread, max diff %g\n", i,
                          c.threads, maxDiff);
                return false;
            }
        }
        MNN_PRINT("LinearAttention prefill thread-count invariance PASSED\n");
        return true;
    }
};
MNNTestSuiteRegister(LinearAttentionPrefillThreadsTest, "op/linear_attention_prefill_threads");

// Padded prefill (e.g. chunk_limits) records the valid prefix count in SequenceStatePolicy::appendLen.
// CPULinearAttention must advance conv/recurrent state only over validLen tokens, zero-fill the padded
// output suffix, and produce the exact same subsequent decode state as an unpadded control run.
class LinearAttentionPaddedAppendTest : public MNNTestCase {
    static bool runGdrCase(int validLen, int paddedLen, bool useC4) {
        const int B = 1, numKHeads = 2, numVHeads = 2, dk = 4, dv = 4, K_conv = 4;
        const int D = 2 * numKHeads * dk + numVHeads * dv;
        const float tol = 1e-3f;

        auto convW = _Input({D, 1, K_conv}, NCHW, halide_type_of<float>());
        fillConvWeight(convW->writeMap<float>(), D * K_conv);

        std::vector<float> prefillQkv(B * D * paddedLen, 0.0f);
        std::vector<float> prefillGate(B * paddedLen * numVHeads, 0.0f);
        std::vector<float> prefillBeta(B * paddedLen * numVHeads, 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int d = 0; d < D; ++d) {
                for (int l = 0; l < paddedLen; ++l) {
                    prefillQkv[(b * D + d) * paddedLen + l] =
                        l < validLen ? ((d * 7 + l * 3) % 13 - 6) * 0.1f : 0.75f;
                }
            }
            for (int l = 0; l < paddedLen; ++l) {
                for (int h = 0; h < numVHeads; ++h) {
                    prefillGate[(b * paddedLen + l) * numVHeads + h] = l < validLen ? -0.1f * ((l + h) % 4 + 1) : -0.8f;
                    prefillBeta[(b * paddedLen + l) * numVHeads + h] = l < validLen ? 0.2f + 0.1f * ((l + h) % 5) : 0.9f;
                }
            }
        }

        std::vector<float> ctrlQkv(B * D * validLen, 0.0f);
        std::vector<float> ctrlGate(B * validLen * numVHeads, 0.0f);
        std::vector<float> ctrlBeta(B * validLen * numVHeads, 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int d = 0; d < D; ++d) {
                for (int l = 0; l < validLen; ++l) {
                    ctrlQkv[(b * D + d) * validLen + l] = prefillQkv[(b * D + d) * paddedLen + l];
                }
            }
            for (int l = 0; l < validLen; ++l) {
                for (int h = 0; h < numVHeads; ++h) {
                    ctrlGate[(b * validLen + l) * numVHeads + h] = prefillGate[(b * paddedLen + l) * numVHeads + h];
                    ctrlBeta[(b * validLen + l) * numVHeads + h] = prefillBeta[(b * paddedLen + l) * numVHeads + h];
                }
            }
        }

        auto runPrefillAndDecode = [&](const std::vector<float>& qkvData, const std::vector<float>& gateData,
                                       const std::vector<float>& betaData, int len, int appendLen,
                                       std::vector<float>& prefillOut, std::vector<float>& decodeOut) -> bool {
            auto meta = MNN::makeSequenceContext();
            auto& seq = *meta->get<MNN::SequenceStatePolicy>();
            auto module = _makeLinearAttentionModuleWithMeta(numKHeads, numVHeads, dk, dv, true, meta);
            if (!module) {
                return false;
            }
            auto makeInputs = [&](const std::vector<float>& q, const std::vector<float>& g,
                                  const std::vector<float>& b, int seqLen) {
                if (useC4) {
                    return std::vector<VARP>{
                        makeC4TokenChannelInput(q, seqLen, D, true),
                        makeC4TokenChannelInput(g, seqLen, numVHeads, false),
                        makeC4TokenChannelInput(b, seqLen, numVHeads, false),
                        convW,
                    };
                }
                auto qVar = _Input({B, D, seqLen}, NCHW, halide_type_of<float>());
                auto gVar = _Input({B, seqLen, numVHeads}, NCHW, halide_type_of<float>());
                auto bVar = _Input({B, seqLen, numVHeads}, NCHW, halide_type_of<float>());
                ::memcpy(qVar->writeMap<float>(), q.data(), q.size() * sizeof(float));
                ::memcpy(gVar->writeMap<float>(), g.data(), g.size() * sizeof(float));
                ::memcpy(bVar->writeMap<float>(), b.data(), b.size() * sizeof(float));
                return std::vector<VARP>{qVar, gVar, bVar, convW};
            };
            auto readOutput = [&](VARP outVar, int seqLen) {
                if (useC4) {
                    const int tokenCount = seqLen * numVHeads;
                    std::vector<float> unpacked(tokenCount * dv, 0.0f);
                    const float* p = outVar->readMap<float>();
                    for (int t = 0; t < tokenCount; ++t) {
                        for (int c = 0; c < dv; ++c) {
                            unpacked[t * dv + c] = p[((c / 4) * tokenCount + t) * 4 + c % 4];
                        }
                    }
                    return unpacked;
                }
                const int n = B * seqLen * numVHeads * dv;
                const float* p = outVar->readMap<float>();
                return std::vector<float>(p, p + n);
            };

            seq.setAppend(appendLen);
            auto out0 = module->onForward(makeInputs(qkvData, gateData, betaData, len));
            if (out0.empty()) {
                return false;
            }
            prefillOut = readOutput(out0[0], len);
            seq.currentLength = appendLen;
            seq.clearErases();
            seq.setAppend(1);

            std::vector<float> decQkv(B * D, 0.0f);
            std::vector<float> decGate(B * numVHeads, -0.25f);
            std::vector<float> decBeta(B * numVHeads, 0.5f);
            fillDeterministic(decQkv.data(), B * D, 0.1f, 0.03f);
            auto out1 = module->onForward(makeInputs(decQkv, decGate, decBeta, 1));
            if (out1.empty()) {
                return false;
            }
            decodeOut = readOutput(out1[0], 1);
            return true;
        };

        std::vector<float> ctrlPrefill, ctrlDecode, trigPrefill, trigDecode;
        if (!runPrefillAndDecode(ctrlQkv, ctrlGate, ctrlBeta, validLen, validLen, ctrlPrefill, ctrlDecode) ||
            !runPrefillAndDecode(prefillQkv, prefillGate, prefillBeta, paddedLen, validLen, trigPrefill, trigDecode)) {
            MNN_PRINT("PaddedAppendTest GDR(valid=%d, padded=%d, c4=%d): forward failed\n", validLen, paddedLen, (int)useC4);
            return false;
        }
        const int validElems = B * validLen * numVHeads * dv;
        for (int i = 0; i < validElems; ++i) {
            if (!std::isfinite(trigPrefill[i]) || fabsf(trigPrefill[i] - ctrlPrefill[i]) > tol) {
                MNN_PRINT("PaddedAppendTest GDR(valid=%d, padded=%d, c4=%d) prefill mismatch at %d: exp=%f got=%f\n",
                          validLen, paddedLen, (int)useC4, i, ctrlPrefill[i], trigPrefill[i]);
                return false;
            }
        }
        for (size_t i = validElems; i < trigPrefill.size(); ++i) {
            if (!std::isfinite(trigPrefill[i]) || fabsf(trigPrefill[i]) > tol) {
                MNN_PRINT("PaddedAppendTest GDR(valid=%d, padded=%d, c4=%d) padded tail non-zero at %zu: got=%f\n",
                          validLen, paddedLen, (int)useC4, i, trigPrefill[i]);
                return false;
            }
        }
        for (size_t i = 0; i < ctrlDecode.size(); ++i) {
            if (!std::isfinite(trigDecode[i]) || fabsf(trigDecode[i] - ctrlDecode[i]) > tol) {
                MNN_PRINT("PaddedAppendTest GDR(valid=%d, padded=%d, c4=%d) decode mismatch at %zu: exp=%f got=%f\n",
                          validLen, paddedLen, (int)useC4, i, ctrlDecode[i], trigDecode[i]);
                return false;
            }
        }
        return true;
    }

    static bool runShortConvCase(int validLen, int paddedLen) {
        const int B = 1, H = 8, D = 3 * H, K_conv = 4;
        const float tol = 1e-3f;
        auto convW = _Input({H, 1, K_conv}, NCHW, halide_type_of<float>());
        fillConvWeight(convW->writeMap<float>(), H * K_conv);

        std::vector<float> prefillQkv(B * D * paddedLen, 0.0f);
        for (int d = 0; d < D; ++d) {
            for (int l = 0; l < paddedLen; ++l) {
                prefillQkv[d * paddedLen + l] = l < validLen ? ((d * 5 + l * 7) % 17 - 8) * 0.08f : 0.9f;
            }
        }
        std::vector<float> ctrlQkv(B * D * validLen, 0.0f);
        for (int d = 0; d < D; ++d) {
            for (int l = 0; l < validLen; ++l) {
                ctrlQkv[d * validLen + l] = prefillQkv[d * paddedLen + l];
            }
        }

        auto runPrefillAndDecode = [&](const std::vector<float>& qkvData, int len, int appendLen,
                                       std::vector<float>& prefillOut, std::vector<float>& decodeOut) -> bool {
            auto meta = MNN::makeSequenceContext();
            auto& seq = *meta->get<MNN::SequenceStatePolicy>();
            auto module = _makeLinearAttentionModuleWithMeta(1, 1, H, H, false, meta, "short_conv");
            if (!module) {
                return false;
            }
            auto makeInputs = [&](const std::vector<float>& q, int seqLen) {
                auto qVar = _Input({B, D, seqLen}, NCHW, halide_type_of<float>());
                auto gVar = _Input({B, seqLen, 1}, NCHW, halide_type_of<float>());
                auto bVar = _Input({B, seqLen, 1}, NCHW, halide_type_of<float>());
                ::memcpy(qVar->writeMap<float>(), q.data(), q.size() * sizeof(float));
                std::fill(gVar->writeMap<float>(), gVar->writeMap<float>() + B * seqLen, 0.0f);
                std::fill(bVar->writeMap<float>(), bVar->writeMap<float>() + B * seqLen, 0.0f);
                return std::vector<VARP>{qVar, gVar, bVar, convW};
            };
            seq.setAppend(appendLen);
            auto out0 = module->onForward(makeInputs(qkvData, len));
            if (out0.empty()) {
                return false;
            }
            const float* p0 = out0[0]->readMap<float>();
            prefillOut.assign(p0, p0 + B * len * H);

            seq.currentLength = appendLen;
            seq.clearErases();
            seq.setAppend(1);
            std::vector<float> decQkv(B * D, 0.0f);
            fillDeterministic(decQkv.data(), B * D, 0.1f, 0.02f);
            auto out1 = module->onForward(makeInputs(decQkv, 1));
            if (out1.empty()) {
                return false;
            }
            const float* p1 = out1[0]->readMap<float>();
            decodeOut.assign(p1, p1 + B * H);
            return true;
        };

        std::vector<float> ctrlPrefill, ctrlDecode, trigPrefill, trigDecode;
        if (!runPrefillAndDecode(ctrlQkv, validLen, validLen, ctrlPrefill, ctrlDecode) ||
            !runPrefillAndDecode(prefillQkv, paddedLen, validLen, trigPrefill, trigDecode)) {
            MNN_PRINT("PaddedAppendTest short_conv(valid=%d, padded=%d): forward failed\n", validLen, paddedLen);
            return false;
        }
        const int validElems = B * validLen * H;
        for (int i = 0; i < validElems; ++i) {
            if (!std::isfinite(trigPrefill[i]) || fabsf(trigPrefill[i] - ctrlPrefill[i]) > tol) {
                MNN_PRINT("PaddedAppendTest short_conv prefill mismatch at %d: exp=%f got=%f\n",
                          i, ctrlPrefill[i], trigPrefill[i]);
                return false;
            }
        }
        for (size_t i = validElems; i < trigPrefill.size(); ++i) {
            if (!std::isfinite(trigPrefill[i]) || fabsf(trigPrefill[i]) > tol) {
                MNN_PRINT("PaddedAppendTest short_conv padded tail non-zero at %zu: got=%f\n", i, trigPrefill[i]);
                return false;
            }
        }
        for (size_t i = 0; i < ctrlDecode.size(); ++i) {
            if (!std::isfinite(trigDecode[i]) || fabsf(trigDecode[i] - ctrlDecode[i]) > tol) {
                MNN_PRINT("PaddedAppendTest short_conv decode mismatch at %zu: exp=%f got=%f\n",
                          i, ctrlDecode[i], trigDecode[i]);
                return false;
            }
        }
        return true;
    }

public:
    virtual ~LinearAttentionPaddedAppendTest() = default;
    virtual bool run(int precision) {
        if (MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_CPU) {
            return true;
        }
        if (!runGdrCase(4, 8, false) || !runGdrCase(1, 4, false) || !runGdrCase(4, 8, true) ||
            !runShortConvCase(3, 6)) {
            return false;
        }
        MNN_PRINT("LinearAttention padded appendLen test PASSED\n");
        return true;
    }
};
MNNTestSuiteRegister(LinearAttentionPaddedAppendTest, "op/linear_attention_padded_append");

#endif // MNN_SUPPORT_TRANSFORMER_FUSE
