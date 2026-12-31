//
//  AttentionTest.cpp
//  MNNTests
//
//  Created by MNN on 2024/07/23.
//  Copyright © 2018, Alibaba Group Holding Limited
//
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include "core/StatePolicies.hpp"
#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>
#include "core/OpCommonUtils.hpp"
#include "core/MNNFileUtils.h"
#include "core/AttentionCommon.hpp"
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
#include "MetalFp8Reference.hpp"
#endif
#include "MNNTestSuite.h"
#include "RuntimeAttr.hpp"
#include "TestUtils.h"
#include <stdlib.h>
#include <vector>
#include <algorithm>
#include <random>
#include <MNN/AutoTime.hpp>
#ifndef _WIN32
#include <dirent.h>
#ifdef MNN_BUILD_FOR_IOS
#include <fcntl.h>
#include <unistd.h>
#endif
#include <sys/resource.h>
#include <signal.h>
#endif

using namespace MNN::Express;
using MNN::SequenceStatePolicy;

int NumHead = 16;
int KvNumHead = 2;
int HeadDim = 128;
const float diff_threshold = 0.001;
const float diff_percent_threshold = 0.1;
// Additive-mask "masked out" bias. Must stay representable in fp16: the float
// minimum becomes -inf in half, and the `(1 - m) * bias` masks below then evaluate
// visible entries as 0 * -inf = NaN, which silently poisons every GPU fp16 result.
const float kMaskNegative = -30000.0f;
const int pastLength = 101;

static const std::shared_ptr<MNN::ModuleContext>& attentionContext() {
    static auto plan = MNN::makeSequenceContext();
    return plan;
}
static MNN::SequenceStatePolicy& attentionSequence() {
    return *attentionContext()->get<MNN::SequenceStatePolicy>();
}

static std::shared_ptr<Module> _makeAttentionModule(int attentionMode = 8, bool outputC4 = false,
                                                    bool forceOpenCLBuffer = false, int numThread = -1,
                                                    const std::shared_ptr<MNN::ModuleContext>& context = attentionContext(),
                                                    const std::string& prefixCacheDir = std::string(),
                                                    bool surroundAttention = false) {
    auto Q = _Input();
    auto K = _Input();
    auto V = _Input();
    auto mask = _Input();
    std::shared_ptr<MNN::OpT> attention(new MNN::OpT);
    attention->type = MNN::OpType_Attention;
    attention->main.type = MNN::OpParameter_AttentionParam;
    attention->main.value = new MNN::AttentionParamT;
    attention->main.AsAttentionParam()->kv_cache = true;
    attention->main.AsAttentionParam()->output_c4 = outputC4;
    auto o = Variable::create(Expr::create(
        attention.get(), surroundAttention ? std::vector<VARP>{_Negative(Q), _Negative(K), _Negative(V), mask}
                                           : std::vector<VARP>{Q, K, V, mask}));
    if (surroundAttention) {
        o = _Negative(o);
    }
    auto buffer = Variable::save({o});
    MNN::ScheduleConfig config;
    auto status = MNNTestSuite::get()->pStaus;
    config.type = (MNNForwardType)status.forwardType;
    MNN::BackendConfig bnConfig;
    bnConfig.memory = (MNN::BackendConfig::MemoryMode)status.memory;
    bnConfig.precision = (MNN::BackendConfig::PrecisionMode)status.precision;
    bnConfig.power = (MNN::BackendConfig::PowerMode)status.power;
    config.backendConfig = &bnConfig;
    if (numThread < 0) {
        numThread = status.thread > 0 ? status.thread : 1;
    }
    config.numThread = forceOpenCLBuffer && status.forwardType == MNN_FORWARD_OPENCL
                           ? MNN_GPU_MEMORY_BUFFER | MNN_GPU_TUNING_NONE
                           : numThread;
    std::shared_ptr<Executor::RuntimeManager> rtmgr(Executor::RuntimeManager::createRuntimeManager(config));
    rtmgr->setHint(MNN::Interpreter::ATTENTION_OPTION, attentionMode);
    if (!prefixCacheDir.empty()) {
        rtmgr->setExternalPath(prefixCacheDir, MNN::Interpreter::EXTERNAL_PATH_PREFIXCACHE_DIR);
    }
    std::shared_ptr<Module> m(rtmgr->getInside()->loadModule({}, {}, {(uint8_t*)buffer.data(), buffer.size()}, rtmgr, nullptr, context));
    return m;
}

// The shared executor creates its OpenCL runtime before any test runs, and a
// RuntimeManager reuses that runtime without re-applying its numThread mode bits,
// so per-module MNN_GPU_MEMORY_BUFFER requests are dropped and memory mode stays
// AUTO (IMAGE on Adreno). The OpenCL Attention op only registers a BUFFER creator,
// so under the shared runtime every case below silently runs on CPU instead. Hold
// one of these for the duration of a run() to execute on a private buffer-mode
// runtime. No-op on other backends.
struct OpenCLBufferScope {
    std::shared_ptr<Executor> mExe;
    std::shared_ptr<ExecutorScope> mScope;
    OpenCLBufferScope() {
        auto status = MNNTestSuite::get()->pStaus;
        if (MNN_FORWARD_OPENCL != (MNNForwardType)status.forwardType) {
            return;
        }
        MNN::BackendConfig bnConfig;
        bnConfig.memory = (MNN::BackendConfig::MemoryMode)status.memory;
        bnConfig.precision = (MNN::BackendConfig::PrecisionMode)status.precision;
        bnConfig.power = (MNN::BackendConfig::PowerMode)status.power;
        mExe = Executor::newExecutor(MNN_FORWARD_OPENCL, bnConfig, MNN_GPU_MEMORY_BUFFER | MNN_GPU_TUNING_NONE);
        mScope.reset(new ExecutorScope(mExe));
    }
};

// The OpenCL attention op stores Q/K/V as half whenever precision != High, while
// the expr decomposition keeps fp32 storage in Normal mode; the op-vs-expr runs
// then disagree by the half rounding of the inputs, so Normal needs a wider
// tolerance than the Low (both half) and High (both float) runs.
static float _opExprDiffThreshold(int precision) {
    return precision == (int)MNN::BackendConfig::Precision_Normal ? 0.05f : 0.01f;
}

struct KVCache {
    VARP pastK;
    VARP pastV;
    VARP pastMask;
    int current = 0;
    KVCache() {
        pastK = _Input({1, KvNumHead, 1, pastLength, HeadDim}, NCHW);
        pastV = _Input({1, KvNumHead, 1, pastLength, HeadDim}, NCHW);
        pastMask = _Input({pastLength}, NCHW);
        ::memset(pastK->writeMap<float>(), 0, pastK->getInfo()->size * sizeof(float));
        ::memset(pastV->writeMap<float>(), 0, pastK->getInfo()->size * sizeof(float));
        for (int v = 0; v < pastLength; ++v) {
            pastMask->writeMap<float>()[v] = kMaskNegative;
        }
    }
};

static VARP _computeAttentionExpr(VARP Q, VARP K, VARP V, VARP mask, KVCache cache) {
    auto qinfo = Q->getInfo();
    auto kinfo = K->getInfo();
    auto vinfo = V->getInfo();
    auto seqLength = qinfo->dim[1];
    auto numHead = qinfo->dim[2];
    auto headDim = qinfo->dim[3];
    auto kvNumHead = kinfo->dim[2];
    auto batch = qinfo->dim[0];
    auto group = numHead / kvNumHead;
    if (mask->getInfo()->type.code == halide_type_int) {
        mask = (_Scalar<float>(1.0) - _Cast<float>(mask)) * _Scalar<float>(kMaskNegative);
    }

    Q = _Reshape(Q, {batch, seqLength, kvNumHead, group, headDim});
    Q = _Transpose(Q, {0, 2, 3, 1, 4});
    K = _Reshape(K, {batch, seqLength, kvNumHead, 1, headDim});
    K = _Transpose(K, {0, 2, 3, 1, 4});

    auto scale = 1.0f / sqrtf(headDim);
    K = K * _Scalar<float>(scale);
    K.fix(VARP::CONSTANT);
    auto QK = _MatMul(Q, K, false, true); // [batch, kvNumHead, group , seq_len, seq_len]
    QK = QK + mask;
    auto QKPast = _MatMul(Q, cache.pastK, false, true);
    QKPast = QKPast + cache.pastMask;
    QK = _Concat({QKPast, QK}, -1);
    QK = _Softmax(QK, -1);
    V = _Reshape(V, {batch, seqLength, kvNumHead, 1, headDim});
    V = _Transpose(V, {0, 2, 3, 1, 4});
    V.fix(VARP::CONSTANT);
    auto totalV = _Concat({cache.pastV, V}, 3);
    auto QKV = _MatMul(QK, totalV, false, false);
    auto info = QKV->getInfo();
    auto O = _Transpose(QKV, {0, 3, 1, 2, 4});
    O = _Reshape(O, {batch, seqLength, -1});
    O.fix(VARP::CONSTANT);
    // Update KVCache
    for (int y = 0; y < kvNumHead; ++y) {
        ::memcpy(cache.pastK->writeMap<float>() + y * pastLength * headDim + cache.current * headDim,
                 K->readMap<float>() + y * seqLength * headDim, seqLength * headDim * sizeof(float));
        ::memcpy(cache.pastV->writeMap<float>() + y * pastLength * headDim + cache.current * headDim,
                 V->readMap<float>() + y * seqLength * headDim, seqLength * headDim * sizeof(float));
    }
    for (int i = 0; i < seqLength; ++i) {
        cache.pastMask->writeMap<float>()[i + cache.current] = 0.0f;
    }
    cache.current += seqLength;
    return O;
}

static std::vector<std::vector<std::vector<float>>> generateRandTensor(int C, int H, int W, int precision) {
    std::vector<std::vector<std::vector<float>>> a;
    a.resize(C);
    for (int i = 0; i < C; i++) {
        a[i].resize(H);
        for (int j = 0; j < H; j++) {
            a[i][j].resize(W);
            for (int k = 0; k < W; k++) {
                if (precision == 2) {
                    a[i][j][k] = ((i + j + k) % 10) * 0.002;
                } else {
                    a[i][j][k] = ((i + j + k) % 10) * 0.16 - 5.6;
                }
            }
        }
    }
    return a;
}

VARP vector_to_var(std::vector<std::vector<std::vector<float>>>& a) {
    int C = a.size();
    int H = a[0].size();
    int W = a[0][0].size();
    VARP var = _Input({1, C, H, W}, NCHW, halide_type_of<float>());
    float* ptr = var->writeMap<float>();
    for (int i = 0; i < C; i++) {
        for (int j = 0; j < H; j++) {
            for (int k = 0; k < W; k++) {
                ptr[i * H * W + j * W + k] = a[i][j][k];
            }
        }
    }
    var->unMap();
    return var;
}

VARP vector_to_c4_value(std::vector<std::vector<std::vector<float>>>& a) {
    int seqLen = a.size();
    int kvNumHead = a[0].size();
    int headDim = a[0][0].size();
    int channel = kvNumHead * headDim;
    VARP var = _Input({seqLen, channel, 1, 1}, NCHW, halide_type_of<float>());
    auto ptr = var->writeMap<float>();
    for (int s = 0; s < seqLen; ++s) {
        for (int h = 0; h < kvNumHead; ++h) {
            for (int d = 0; d < headDim; ++d) {
                int c = h * headDim + d;
                ptr[s * channel + c] = a[s][h][d];
            }
        }
    }
    var->unMap();
    return _Convert(var, NC4HW4);
}

VARP vector_to_var(std::vector<std::vector<int>>& a) {
    int H = a.size();
    int W = a[0].size();
    VARP var = _Input({1, 1, H, W}, NCHW, halide_type_of<int>());
    int* ptr = var->writeMap<int>();
    for (int i = 0; i < H; i++) {
        for (int j = 0; j < W; j++) {
            ptr[i * W + j] = a[i][j];
        }
    }
    var->unMap();
    return var;
}

static std::vector<std::vector<std::vector<float>>>
computeAttention(std::vector<std::vector<std::vector<float>>>& query, std::vector<std::vector<std::vector<float>>>& key,
                 std::vector<std::vector<std::vector<float>>>& value, std::vector<std::vector<int>>& mask, int seq_len,
                 int kv_seq_len) {
    int group_size = NumHead / KvNumHead;
    std::vector<std::vector<std::vector<float>>> output(seq_len);
    for (int i = 0; i < seq_len; i++) {
        output[i].resize(NumHead);
        for (int j = 0; j < NumHead; j++) {
            output[i][j].resize(HeadDim);
        }
    }
    for (int h = 0; h < NumHead; h++) {
        int kv_h = h / group_size;
        /*---- Q * K ----*/
        std::vector<std::vector<float>> qk(seq_len, std::vector<float>(kv_seq_len, 0.0f));
        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < kv_seq_len; j++) {
                qk[i][j] = 0.0f;
                for (int k = 0; k < HeadDim; k++) {
                    qk[i][j] += query[i][h][k] * key[j][kv_h][k];
                }
            }
        }
        /*---- Mask QK ----*/
        if (mask.size() > 0) {
            float scale = 1.0 / sqrt(HeadDim);
            if (mask[0].size() == seq_len) {
                auto diff = kv_seq_len - seq_len;
                for (int i = 0; i < seq_len; i++) {
                    for (int j = 0; j < seq_len; j++) {
                        qk[i][j + diff] = qk[i][j + diff] * scale + (1.f - mask[i][j]) * kMaskNegative;
                    }
                }
            } else {
                for (int i = 0; i < seq_len; i++) {
                    for (int j = 0; j < kv_seq_len; j++) {
                        qk[i][j] = qk[i][j] * scale + (1.f - mask[i][j]) * kMaskNegative;
                    }
                }
            }
        } else {
            float scale = 1.0 / sqrt(HeadDim);
            for (int i = 0; i < seq_len; i++) {
                for (int j = 0; j < kv_seq_len; j++) {
                    qk[i][j] *= scale;
                }
            }
        }
        /*---- Softmax QK ----*/
        for (int i = 0; i < seq_len; i++) {
            float maxValue = qk[i][0];
            for (int j = 1; j < kv_seq_len; j++) {
                maxValue = ALIMAX(maxValue, qk[i][j]);
            }
            for (int j = 0; j < kv_seq_len; j++) {
                qk[i][j] -= maxValue;
            }
            float sum = 0.0f;
            for (int j = 0; j < kv_seq_len; j++) {
                sum += exp(qk[i][j]);
            }
            for (int j = 0; j < kv_seq_len; j++) {
                qk[i][j] = exp(qk[i][j]) / sum;
            }
        }
        /*---- QK * V ----*/
        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < HeadDim; j++) {
                output[i][h][j] = 0.0f;
                for (int k = 0; k < kv_seq_len; k++) {
                    output[i][h][j] += qk[i][k] * value[k][kv_h][j];
                }
            }
        }
    }
    return output;
}

class NaiveAttention {
private:
    std::vector<std::vector<std::vector<float>>> mPastKey, mPastValue;
    int mPastLen;

public:
    NaiveAttention() : mPastLen(0) {}
    ~NaiveAttention() = default;
    // Push prefill K/V into history WITHOUT computing attention. The wide-KV-block boundary
    // test needs kv cache filled past 2048 rows; running onExecute for that prefill would cost
    // O(kv^2) scalar work (~10 GFLOP at kv=2040). Only the decode steps need a reference.
    void appendHistory(std::vector<std::vector<std::vector<float>>>& key,
                       std::vector<std::vector<std::vector<float>>>& value, int seq_len) {
        for (int i = 0; i < seq_len; i++) {
            mPastKey.push_back(key[i]);
            mPastValue.push_back(value[i]);
        }
        mPastLen += seq_len;
    }
    void rollback(int remove) {
        if (remove > 0 && remove <= mPastLen) {
            mPastLen -= remove;
            mPastKey.resize(mPastLen);
            mPastValue.resize(mPastLen);
        }
    }
    int pastLen() const { return mPastLen; }
    std::vector<std::vector<std::vector<float>>> onExecute(std::vector<std::vector<std::vector<float>>>& query,
                                                           std::vector<std::vector<std::vector<float>>>& key,
                                                           std::vector<std::vector<std::vector<float>>>& value,
                                                           std::vector<std::vector<int>>& mask, int seq_len) {
        for (int i = 0; i < seq_len; i++) {
            mPastKey.push_back(key[i]);
            mPastValue.push_back(value[i]);
        }
        mPastLen += seq_len;
        return computeAttention(query, mPastKey, mPastValue, mask, seq_len, mPastLen);
    }
};

class AttentionTest : public MNNTestCase {
protected:
    std::vector<std::vector<std::vector<float>>> query;
    std::vector<std::vector<std::vector<float>>> key;
    std::vector<std::vector<std::vector<float>>> value;
    std::vector<std::vector<int>> mask;
    std::vector<std::vector<std::vector<float>>> expected_result;
    VARP Query, Key, Value, Mask, Output;
    VARP Query1, Key1, Value1, Mask1;

public:
    AttentionTest() = default;
    virtual ~AttentionTest() = default;
    void generateInput(int seq_len, int precision, bool genDecodeInput = false) {
        query = generateRandTensor(seq_len, NumHead, HeadDim, precision);
        key = generateRandTensor(seq_len, KvNumHead, HeadDim, precision);
        value = generateRandTensor(seq_len, KvNumHead, HeadDim, precision);
        Query = vector_to_var(query);
        Key = vector_to_var(key);
        Value = vector_to_var(value);
        if (genDecodeInput) {
            auto vecquery = generateRandTensor(1, NumHead, HeadDim, precision);
            auto veckey = generateRandTensor(1, KvNumHead, HeadDim, precision);
            auto vecvalue = generateRandTensor(1, KvNumHead, HeadDim, precision);
            Query1 = vector_to_var(vecquery);
            Key1 = vector_to_var(veckey);
            Value1 = vector_to_var(vecvalue);
        }
    }
    void generateChunkMask(int seq_len, int kv_seq_len, int chunk_size, bool genDecodeInput = false) {
        // 防止除以0
        if (chunk_size <= 0)
            chunk_size = 1;

        mask.resize(seq_len);

        // 计算历史长度 (Gap)，用于处理 KV 长度大于 Seq 长度的情况 (Right Alignment)
        // j < gap 的部分通常被视为 History，默认可见
        int gap = kv_seq_len - seq_len;

        for (int i = 0; i < seq_len; i++) {
            mask[i].resize(kv_seq_len);

            // --- 核心逻辑对应 ---
            // MNN Expr: auto N = _Divide(i, rankVar) * rankVar + rankVar;
            // i 是当前行 (Query)，计算当前块的右边界 (不包含)
            // 比如 rank=2, i=0, block_end_rel=2; i=2, block_end_rel=4
            int block_end_rel = (i / chunk_size) * chunk_size + chunk_size;

            for (int j = 0; j < kv_seq_len; j++) {
                // 将 j 转换为相对于当前 seq_len 的坐标
                int j_rel = j - gap;

                if (j_rel < 0) {
                    // 情况 1: j 在 Gap 区域 (历史 KV Cache)
                    // 通常历史数据对当前所有 Token 都是可见的
                    mask[i][j] = 1;
                } else {
                    // 情况 2: j 在当前处理的序列范围内
                    // 对应 MNN Expr: _Less(j, N)
                    if (j_rel < block_end_rel) {
                        mask[i][j] = 1;
                    } else {
                        mask[i][j] = 0;
                    }
                }
            }
        }

        // 转为 VARP 并处理成 -inf / 0.0 格式
        Mask = vector_to_var(mask);
        Mask = (_Scalar<float>(1.0) - _Cast<float>(Mask)) * _Scalar<float>(kMaskNegative);

        // Decode Input 部分通常保持全 1 (即看清所有历史)，或者根据需求修改
        if (genDecodeInput) {
            std::vector<std::vector<int>> vecmask;
            vecmask.resize(1);
            vecmask[0].resize(attentionSequence().currentLength + 1);
            for (int i = 0; i < attentionSequence().currentLength + 1; ++i) {
                vecmask[0][i] = 1;
            }
            Mask1 = vector_to_var(vecmask);
            Mask1 = (_Scalar<float>(1.0) - _Cast<float>(Mask1)) * _Scalar<float>(kMaskNegative);
        }
    }

    void generateMask(int seq_len, int kv_seq_len, bool genDecodeInput = false) {
        mask.resize(seq_len);
        for (int i = 0; i < seq_len; i++) {
            mask[i].resize(kv_seq_len);
            for (int j = 0; j < kv_seq_len; j++) {
                if (j - i <= kv_seq_len - seq_len) {
                    mask[i][j] = 1;
                } else {
                    mask[i][j] = 0;
                }
            }
        }
        Mask = _Input({}, NCHW, halide_type_of<float>());
        Mask1 = _Input({}, NCHW, halide_type_of<float>());
        Mask->writeMap<float>()[0] = 0.0f;
        Mask1->writeMap<float>()[0] = 0.0f;
    }

    bool compareResult(int seq_len) {
        const float* resultPtr = Output->readMap<float>();
        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < NumHead; j++) {
                for (int k = 0; k < HeadDim; k++) {
                    float got = resultPtr[i * NumHead * HeadDim + j * HeadDim + k];
                    float diff = fabs(got - expected_result[i][j][k]);
                    float diff_percent = fabs(diff / expected_result[i][j][k]);
                    // `diff > threshold` is false for NaN, so NaN output would pass silently.
                    if (got != got) {
                        printf("Result NaN: expected %lf but got nan in Attention Test\n", expected_result[i][j][k]);
                        printf("Error Position: Output[%d][%d][%d]\n", i, j, k);
                        return false;
                    }
                    if (diff > diff_threshold && diff_percent > diff_percent_threshold) {
                        printf("Result Mismatch: expected %lf but got %lf in CPU Attention Test\n",
                               expected_result[i][j][k], resultPtr[i * NumHead * HeadDim + j * HeadDim + k]);
                        printf("Error Position: Output[%d][%d][%d]\n", i, j, k);
                        return false;
                    }
                }
            }
        }
        Output->unMap();
        return true;
    }

    virtual bool run(int precision) {
        OpenCLBufferScope clBufferScope;
        srand(2024);
        // unit test 1
        {
            std::shared_ptr<NaiveAttention> naiveAttention(new NaiveAttention);
            // A shared reader without its writer must fail at load, before forward or clone.
            if (MNNTestSuite::get()->pStaus.forwardType == MNN_FORWARD_CPU) {
                MNN::OpT attention;
                attention.type = MNN::OpType_Attention;
                attention.main.type = MNN::OpParameter_AttentionParam;
                attention.main.value = new MNN::AttentionParamT;
                attention.main.AsAttentionParam()->kv_cache = true;
                attention.main.AsAttentionParam()->kv_shared_layer_index = 7;
                auto reader = Variable::create(Expr::create(&attention, {_Input(), _Input(), _Input(), _Input()}));
                auto buffer = Variable::save({reader});
                std::shared_ptr<Module> invalid(Module::load({}, {}, reinterpret_cast<const uint8_t*>(buffer.data()), buffer.size()));
                MNNTEST_ASSERT(!invalid);
            }
            int seq_len = 10;
            generateInput(seq_len, precision);
            generateMask(seq_len, seq_len);
            expected_result = naiveAttention->onExecute(query, key, value, mask, seq_len);
            auto attn = _makeAttentionModule();
            attentionSequence().setAppend(seq_len);
            Output = attn->onForward({Query, Key, Value, Mask})[0];
            attentionSequence().sync();
            KVCache kvCache;
            bool pass = compareResult(seq_len);
            if (!pass) {
                printf("Error: LowerTriangular Attention with kv_cache unit test failed!\n");
                return false;
            }

            /* generate mask expr */
            /* generate mask expr */
            auto MaskExpr = vector_to_var(mask);
            MaskExpr = (_Scalar<float>(1.0) - _Cast<float>(MaskExpr)) * _Scalar<float>(kMaskNegative);
            Output = _computeAttentionExpr(Query, Key, Value, MaskExpr, kvCache);
            pass = compareResult(seq_len);
            if (!pass) {
                FUNC_PRINT(1);
                return false;
            }
            // naiveAttention with history is error, use expr to test
            Output = _computeAttentionExpr(Query, Key, Value, MaskExpr, kvCache);
            attentionSequence().setAppend(seq_len);
            auto output2 = attn->onForward({Query, Key, Value, Mask})[0];
            attentionSequence().sync();
            auto diff = _ReduceMax(output2 - Output)->readMap<float>()[0];
            if (diff >= _opExprDiffThreshold(precision)) {
                FUNC_PRINT_ALL(diff, f);
                return false;
            }
        }
        // unit test 3
        // Skipping must not return from run(): the long-prefill cases below have to
        // keep running on every backend.
        //
        // This is the kv_cache=false + no-mask-input form, i.e. what the converter's
        // FuseFmhaV2 / FuseSelfAttentionV2 / V3 passes emit when the source subgraph
        // has no mask arithmetic at all. The reference is computed with an empty mask,
        // so the expected semantics is full bidirectional attention. CPU used to be
        // skipped here under "TODO: CPU support kv_cache == false" because it read an
        // absent mask as causal unconditionally and failed at Output[0][1][9]; it now
        // shares Metal's rule (causal requires kv_cache) via IsAttentionMaskCausal.
        bool skipNoKvCache = false;
        {
            auto rtInfo = ExecutorScope::Current()->getRuntime().first;
            // OpenCL used to fail here at the same Output[0][1][9] (measured on an Apple
            // M4 host): in attention_flash_prefill_buf.cl the causal branch was the bare
            // `#else` of `#if defined(ADD_MASK) || defined(SET_MASK)`, so the kernel was
            // causal whenever no per-element mask macro was set, and the -DDEFAULT_MASK
            // build option was vestigial. The kernel now has an explicit -DNO_MASK state
            // that AttentionBufExecution selects by the shared shape classification
            // (causal requires kv_cache), the same rule CPU and Metal use.
            //
            // Vulkan stays skipped: not verified at all -- this host has no libvulkan, so
            // the backend fails to load ("Don't support 7"). The original note blamed a
            // CPU fallback crash; that was never re-examined. Reading the code, Vulkan
            // maps an absent or rank-0 mask to maskMode 0, which its shaders treat as no
            // masking, so it may well be correct here -- but do not un-skip without
            // running it.
            for (auto& rt : rtInfo) {
                if (rt.first == MNN_FORWARD_VULKAN) {
                    skipNoKvCache = true;
                }
            }
        }
        if (!skipNoKvCache) {
            std::shared_ptr<NaiveAttention> naiveAttention(new NaiveAttention);
            std::shared_ptr<MNN::OpT> attention(new MNN::OpT);
            attention->type = MNN::OpType_Attention;
            attention->main.type = MNN::OpParameter_AttentionParam;
            attention->main.value = new MNN::AttentionParamT;
            attention->main.AsAttentionParam()->kv_cache = false;
            int seq_len = 128;
            generateInput(seq_len, precision);
            mask.clear();
            expected_result = naiveAttention->onExecute(query, key, value, mask, seq_len);
            Output = Variable::create(Expr::create(attention.get(), {Query, Key, Value}));
            bool pass = compareResult(seq_len);
            if (!pass) {
                printf("Error: Attention without kv_cacheunit test failed!\n");
                return false;
            }
        }
        // Long causal prefill: exercises the tiled prefill kernels (three-stage
        // and fused flash-attn variants) past their 32/16-wide tile boundaries.
        // 100 is a multiple of neither, so it covers both q and kv tail blocks.
        {
            for (int seq_len : {64, 100}) {
                std::shared_ptr<NaiveAttention> naiveAttention(new NaiveAttention);
                generateInput(seq_len, precision);
                generateMask(seq_len, seq_len);
                expected_result = naiveAttention->onExecute(query, key, value, mask, seq_len);
                auto attn = _makeAttentionModule();
                attentionSequence().currentLength = 0;
                attentionSequence().setAppend(seq_len);
                Output = attn->onForward({Query, Key, Value, Mask})[0];
                attentionSequence().sync();
                if (!compareResult(seq_len)) {
                    printf("Error: long causal prefill (seq_len=%d) unit test failed!\n", seq_len);
                    return false;
                }
            }
        }
        // Materialized mask: the operator gets a real mask plane instead of the causal sentinel.
        // generateMask only ever hands the operator the scalar sentinel, so the backends' additive
        // mask paths had no coverage at all -- on OpenCL that is the whole -DADD_MASK variant of
        // the prefill kernels. seq_len 16 sits on the boundary where a backend may start tuning
        // between branches, 64 is past it.
        {
            for (int seq_len : {16, 64}) {
                std::shared_ptr<NaiveAttention> naiveAttention(new NaiveAttention);
                generateInput(seq_len, precision);
                generateMask(seq_len, seq_len);
                expected_result = naiveAttention->onExecute(query, key, value, mask, seq_len);
                // 1 where attended, 0 where masked -> 0.0f / kMaskNegative, i.e. an additive mask.
                auto maskPlane = vector_to_var(mask);
                maskPlane = (_Scalar<float>(1.0) - _Cast<float>(maskPlane)) * _Scalar<float>(kMaskNegative);
                auto attn = _makeAttentionModule();
                attentionSequence().currentLength = 0;
                attentionSequence().setAppend(seq_len);
                Output = attn->onForward({Query, Key, Value, maskPlane})[0];
                attentionSequence().sync();
                if (!compareResult(seq_len)) {
                    printf("Error: materialized mask (seq_len=%d) unit test failed!\n", seq_len);
                    return false;
                }
            }
        }
        // Non-causal materialized mask (chunked attention / sliding window). The case above is
        // lower-triangular, so a backend that quietly assumes causality still passes it. This plane is
        // long enough to land past the threshold where the backends start measuring the tiled
        // prefill paths against each other, so the branch actually taken is the fused one.
        {
            for (int seq_len : {64}) {
                std::shared_ptr<NaiveAttention> naiveAttention(new NaiveAttention);
                generateInput(seq_len, precision);
                generateChunkMask(seq_len, seq_len, 16);
                expected_result = naiveAttention->onExecute(query, key, value, mask, seq_len);
                auto attn = _makeAttentionModule();
                attentionSequence().currentLength = 0;
                attentionSequence().setAppend(seq_len);
                Output = attn->onForward({Query, Key, Value, Mask})[0];
                attentionSequence().sync();
                if (!compareResult(seq_len)) {
                    printf("Error: non-causal materialized mask (seq_len=%d) unit test failed!\n", seq_len);
                    return false;
                }
            }
        }
        // The mask determines the sliding window.
        {
            const int seqLen = 64;
            const int window = 16;
            generateInput(seqLen, precision);
            mask.assign(seqLen, std::vector<int>(seqLen, 0));
            for (int q = 0; q < seqLen; ++q) {
                for (int k = std::max(0, q - window + 1); k <= q; ++k) {
                    mask[q][k] = 1;
                }
            }
            auto maskPlane = (_Scalar<float>(1.0) - _Cast<float>(vector_to_var(mask))) *
                             _Scalar<float>(kMaskNegative);
            NaiveAttention naiveAttention;
            expected_result = naiveAttention.onExecute(query, key, value, mask, seqLen);
            auto attn = _makeAttentionModule();
            attentionSequence().currentLength = 0;
            attentionSequence().setActions({});
            attentionSequence().setAppend(seqLen);
            Output = attn->onForward({Query, Key, Value, maskPlane})[0];
            attentionSequence().sync();
            if (!compareResult(seqLen)) {
                printf("Error: sliding-window mask unit test failed!\n");
                return false;
            }
        }
        // Chunked prefill: a second prefill on top of a non-empty kv cache, handed a mask plane
        // that spans the whole kv axis. This is what an LLM does when it splits a long prompt,
        // and nothing else here covered it: the non-causal block above runs a single prefill, so its
        // plane never has to span history columns plus new tokens.
        {
            const int chunk = 64;
            std::shared_ptr<NaiveAttention> naiveAttention(new NaiveAttention);
            auto attn = _makeAttentionModule();
            attentionSequence().currentLength = 0;
            for (int step = 0; step < 2; ++step) {
                generateInput(chunk, precision);
                generateChunkMask(chunk, chunk * (step + 1), 16);
                expected_result = naiveAttention->onExecute(query, key, value, mask, chunk);
                attentionSequence().setAppend(chunk);
                Output = attn->onForward({Query, Key, Value, Mask})[0];
                attentionSequence().sync();
                if (!compareResult(chunk)) {
                    printf("Error: chunked prefill (step=%d) unit test failed!\n", step);
                    return false;
                }
            }
        }
        // Integer mask plane: 1 where attended, 0 where masked, and the backend applies the
        // -inf itself rather than being handed a bias. A distinct kernel variant from the
        // additive plane above (-DSET_MASK vs -DADD_MASK on OpenCL), and until now an untested
        // one. Only OpenCL and Metal implement it -- CPU and Vulkan read the mask as float and
        // would reinterpret the integers -- so the case is scoped to those two.
        {
            auto forwardType = (MNNForwardType)MNNTestSuite::get()->pStaus.forwardType;
            if (MNN_FORWARD_OPENCL == forwardType || MNN_FORWARD_METAL == forwardType) {
                for (int seq_len : {16, 64}) {
                    std::shared_ptr<NaiveAttention> naiveAttention(new NaiveAttention);
                    generateInput(seq_len, precision);
                    generateMask(seq_len, seq_len);
                    expected_result = naiveAttention->onExecute(query, key, value, mask, seq_len);
                    auto maskPlane = vector_to_var(mask);
                    auto attn = _makeAttentionModule();
                    attentionSequence().currentLength = 0;
                    attentionSequence().setAppend(seq_len);
                    Output = attn->onForward({Query, Key, Value, maskPlane})[0];
                    attentionSequence().sync();
                    if (!compareResult(seq_len)) {
                        printf("Error: integer mask (seq_len=%d) unit test failed!\n", seq_len);
                        return false;
                    }
                }
            }
        }
        // Mask plane with fewer rows than the query. The trailing query rows it does not reach are
        // left unmasked, mirroring what the kv axis already does for the history columns it does
        // not reach -- the convention Vulkan's attention_fused.comp applies with `q < maskQlen`.
        // OpenCL used to refuse the shape outright; short prefill claimed to take it but rearranged
        // the plane with a maskQlen stride and read it back with a seqlen one.
        {
            auto forwardType = (MNNForwardType)MNNTestSuite::get()->pStaus.forwardType;
            if (MNN_FORWARD_OPENCL == forwardType) {
                for (int seq_len : {16, 64}) {
                    const int maskQlen = seq_len / 2;
                    std::shared_ptr<NaiveAttention> naiveAttention(new NaiveAttention);
                    generateInput(seq_len, precision);
                    generateMask(seq_len, seq_len);
                    std::vector<std::vector<int>> shortMask(mask.begin(), mask.begin() + maskQlen);
                    // The reference sees the rows the plane omits as fully visible.
                    for (int i = maskQlen; i < seq_len; ++i) {
                        std::fill(mask[i].begin(), mask[i].end(), 1);
                    }
                    expected_result = naiveAttention->onExecute(query, key, value, mask, seq_len);
                    auto maskPlane = vector_to_var(shortMask);
                    maskPlane = (_Scalar<float>(1.0) - _Cast<float>(maskPlane)) * _Scalar<float>(kMaskNegative);
                    auto attn = _makeAttentionModule();
                    attentionSequence().currentLength = 0;
                    attentionSequence().setAppend(seq_len);
                    Output = attn->onForward({Query, Key, Value, maskPlane})[0];
                    attentionSequence().sync();
                    if (!compareResult(seq_len)) {
                        printf("Error: short mask plane (seq_len=%d maskQlen=%d) unit test failed!\n", seq_len,
                               maskQlen);
                        return false;
                    }
                }
            }
        }
        return true;
    }
};

MNNTestSuiteRegister(AttentionTest, "op/attention");

namespace {
const char* kAttentionPrefixCacheDir = "prefixcache";

struct AttentionPrefixCacheFiles {
    explicit AttentionPrefixCacheFiles(const std::string& cacheName,
                                       const std::string& cacheDir = kAttentionPrefixCacheDir)
        : name(cacheName), dir(cacheDir) { clear(); }
    ~AttentionPrefixCacheFiles() { clear(); }
    std::string path(const char* suffix) const {
        return MNNFilePathConcat(dir, name) + "_0" + suffix;
    }
    void clear() const {
        for (auto suffix : {".k", ".v", "_sync.k", "_sync.v"}) {
            ::remove(path(suffix).c_str());
        }
    }
    size_t size(const char* suffix) const {
        auto fd = MNNOpenFile(path(suffix).c_str(), MNN_FILE_READ);
        if (fd == INVALID_FILE) {
            return INVALID_SIZE;
        }
        auto result = MNNGetFileSize(fd);
        MNNCloseFile(fd);
        return result;
    }
    bool resize(const char* suffix, size_t bytes) const {
        auto fd = MNNCreateFile(path(suffix).c_str());
        if (fd == INVALID_FILE) {
            return false;
        }
        bool result = MNNSetFileSize(fd, bytes) == NO_ERROR;
        MNNCloseFile(fd);
        return result;
    }
    std::string baseName(const char* suffix) const {
        return name + "_0" + suffix;
    }
    std::string name;
    std::string dir;
};

static bool readAttentionOutput(const std::shared_ptr<Module>& module, const VARPS& inputs,
                                std::vector<float>& output) {
    auto outputs = module->onForward(inputs);
    if (outputs.empty() || outputs[0] == nullptr || outputs[0]->getInfo() == nullptr) {
        return false;
    }
    auto ptr = outputs[0]->readMap<float>();
    if (ptr == nullptr) {
        return false;
    }
    output.assign(ptr, ptr + outputs[0]->getInfo()->size);
    return true;
}

static bool compareAttentionOutputs(const std::vector<float>& expected, const std::vector<float>& actual,
                                    float tolerance, const char* testName) {
    if (expected.size() != actual.size()) {
        MNN_ERROR("%s: output size mismatch, expected %zu, got %zu\n", testName, expected.size(), actual.size());
        return false;
    }
    for (int i = 0; i < expected.size(); ++i) {
        if (fabsf(expected[i] - actual[i]) > tolerance) {
            MNN_ERROR("%s: output mismatch at %d, expected %.6f, got %.6f\n", testName, i, expected[i], actual[i]);
            return false;
        }
    }
    return true;
}

static size_t prefixCacheBytesPerElement() {
    return MNNTestSuite::get()->pStaus.precision == MNN::BackendConfig::Precision_High ? sizeof(float)
                                                                                       : sizeof(uint16_t);
}
} // namespace

class AttentionPrefixCacheChunkedWriteTest : public AttentionTest {
public:
    virtual bool run(int precision) {
        auto forwardType = MNNTestSuite::get()->pStaus.forwardType;
        if (forwardType != MNN_FORWARD_OPENCL && forwardType != MNN_FORWARD_METAL) {
            return true;
        }
        OpenCLBufferScope clBufferScope;
        // Metal pre-reserves mExpandChunk rows, so growth jumps by the reserve; chunk must exceed it.
        const bool isMetal = forwardType == MNN_FORWARD_METAL;
        const int chunk = isMetal ? 128 : 8;
        AttentionPrefixCacheFiles files("attention_chunked_write");
        auto meta = MNN::makeSequenceContext();
        auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
        sequence.prefixFileName = files.name;
        sequence.prefixAction = SequenceStatePolicy::PrefixAction::Save;
        sequence.layerCount = 1;
        sequence.prefixSessionId = 1;
        auto module = _makeAttentionModule(8, false, true, 1, meta, kAttentionPrefixCacheDir);
        if (!module) {
            return false;
        }
        size_t firstKeyBytes = 0;
        size_t firstValueBytes = 0;
        for (int step = 0; step < 2; ++step) {
            srand(2024 + step);
            generateInput(chunk, precision);
            generateMask(chunk, chunk);
            sequence.setAppend(chunk);
            std::vector<float> output;
            if (!readAttentionOutput(module, {Query, Key, Value, Mask}, output)) {
                return false;
            }
            sequence.sync();
            if (step == 0) {
                firstKeyBytes = files.size(".k");
                firstValueBytes = files.size(".v");
                if (firstKeyBytes == 0 || firstValueBytes == 0) {
                    return false;
                }
            }
        }
        size_t keyBytes = files.size(".k");
        size_t valueBytes = files.size(".v");
        const bool sizeOk = isMetal ? (keyBytes > firstKeyBytes && valueBytes > firstValueBytes)
                                    : (keyBytes == firstKeyBytes * 2 && valueBytes == firstValueBytes * 2);
        if (!sizeOk) {
            MNN_ERROR("Chunked prefix cache size mismatch: first key=%zu, value=%zu; final key=%zu, value=%zu\n",
                      firstKeyBytes, firstValueBytes, keyBytes, valueBytes);
            return false;
        }
        return true;
    }
};
MNNTestSuiteRegister(AttentionPrefixCacheChunkedWriteTest, "op/attention_prefix_cache_chunked_write");

class AttentionCapacityTest : public AttentionTest {
public:
    bool run(int precision) override {
        OpenCLBufferScope clBufferScope;
        auto baselineMeta = MNN::makeSequenceContext();
        auto& baselineSequence = *baselineMeta->get<MNN::SequenceStatePolicy>();
        auto plannedMeta = MNN::makeSequenceContext();
        auto& plannedSequence = *plannedMeta->get<MNN::SequenceStatePolicy>();
        auto baseline = _makeAttentionModule(8, false, false, -1, baselineMeta);
        auto planned = _makeAttentionModule(8, false, false, -1, plannedMeta);
        if (!baseline || !planned) {
            return false;
        }
        std::shared_ptr<Module> baselineDecode;
        std::shared_ptr<Module> plannedDecode;
        for (size_t capacity : {512, 8192, 128}) {
            baselineSequence.erase(0, baselineSequence.currentLength);
            plannedSequence.erase(0, plannedSequence.currentLength);
            plannedSequence.capacity = capacity;
            for (int seqLen : {64, 64, 1, 1, 1, 1, 1, 1, 129, 1, 1, 1, 1, 1, 1}) {
                generateInput(seqLen, precision);
                generateMask(seqLen, seqLen);
                baselineSequence.setAppend(seqLen);
                plannedSequence.setAppend(seqLen);
                std::vector<float> expected;
                std::vector<float> actual;
                MNN::StepScope scope;
                MNNTEST_ASSERT(plannedSequence.prepare(scope) == MNN::SequenceStateError::None);
                MNNTEST_ASSERT(scope.beginExecution());
                auto baselineModule = seqLen == 1 ? baselineDecode : baseline;
                auto plannedModule = seqLen == 1 ? plannedDecode : planned;
                if (!readAttentionOutput(baselineModule, {Query, Key, Value, Mask}, expected) ||
                    !readAttentionOutput(plannedModule, {Query, Key, Value, Mask}, actual)) {
                    return false;
                }
                if (!baselineDecode) {
                    // Shape-less test modules create their executions on the first forward.
                    baselineDecode.reset(Module::clone(baseline.get()));
                    plannedDecode.reset(Module::clone(planned.get()));
                    if (!baselineDecode || !plannedDecode) {
                        return false;
                    }
                }
                baselineSequence.sync();
                MNNTEST_ASSERT(scope.commit());
                MNNTEST_ASSERT(plannedMeta->sessions.size() == 1 && !plannedMeta->sessions.front().expired());
                for (float value : actual) {
                    if (!std::isfinite(value)) {
                        return false;
                    }
                }
                if (!compareAttentionOutputs(expected, actual, precision == 2 ? 0.05f : 0.001f,
                                             "attention_capacity")) {
                    return false;
                }
            }
            // Drop the allocating Session while its clones still need the same KV buffers.
            planned.reset(Module::clone(plannedDecode.get()));
            MNNTEST_ASSERT(planned && plannedMeta->sessions.size() == 1 && !plannedMeta->sessions.front().expired());
            plannedSequence.capacity = plannedSequence.currentLength + 4096;
            baselineSequence.setAppend(64);
            plannedSequence.setAppend(64);
            generateInput(64, precision);
            generateMask(64, 64);
            std::vector<float> expected;
            std::vector<float> actual;
            if (!readAttentionOutput(baseline, {Query, Key, Value, Mask}, expected) ||
                !readAttentionOutput(planned, {Query, Key, Value, Mask}, actual) ||
                !compareAttentionOutputs(expected, actual, precision == 2 ? 0.05f : 0.001f,
                                         "attention_capacity_append")) {
                return false;
            }
            baselineSequence.sync();
            plannedSequence.sync();
            for (const auto& meta : {baselineMeta, plannedMeta}) {
                auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
                const int start = sequence.currentLength - 128;
                sequence.erase(start, 5);
                sequence.erase(start + 22, 106);
            }
            baselineSequence.setAppend(32);
            plannedSequence.setAppend(32);
            plannedSequence.capacity = plannedSequence.currentLength + 8192;
            generateInput(32, precision);
            generateMask(32, 32);
            if (!readAttentionOutput(baseline, {Query, Key, Value, Mask}, expected) ||
                !readAttentionOutput(planned, {Query, Key, Value, Mask}, actual) ||
                !compareAttentionOutputs(expected, actual, precision == 2 ? 0.05f : 0.001f,
                                         "attention_capacity_reserve")) {
                return false;
            }
            baselineSequence.sync();
            plannedSequence.sync();
        }
        // Stable input bindings let decode replay arm on Metal. Compare a planned
        // capacity against the organic baseline on the same backend path so fp16
        // rounding cancels; a reserve compaction run twice on replay fallback would
        // make the planned module diverge.
        auto baseMeta = MNN::makeSequenceContext();
        auto& baseSequence = *baseMeta->get<MNN::SequenceStatePolicy>();
        auto planMeta = MNN::makeSequenceContext();
        auto& planSequence = *planMeta->get<MNN::SequenceStatePolicy>();
        auto baseMod = _makeAttentionModule(8, false, false, -1, baseMeta);
        auto planMod = _makeAttentionModule(8, false, false, -1, planMeta);
        if (!baseMod || !planMod) {
            return false;
        }
        generateInput(200, precision);
        generateMask(200, 200);
        ::memset(Query->writeMap<float>(), 0, Query->getInfo()->size * sizeof(float));
        ::memset(Key->writeMap<float>(), 0, Key->getInfo()->size * sizeof(float));
        auto values = Value->writeMap<float>();
        for (int token = 0; token < 200; ++token) {
            for (int i = 0; i < KvNumHead * HeadDim; ++i) {
                values[token * KvNumHead * HeadDim + i] = token;
            }
        }
        baseSequence.setAppend(200);
        planSequence.setAppend(200);
        std::vector<float> expected;
        std::vector<float> actual;
        if (!readAttentionOutput(baseMod, {Query, Key, Value, Mask}, expected) ||
            !readAttentionOutput(planMod, {Query, Key, Value, Mask}, actual)) {
            return false;
        }
        baseSequence.sync();
        planSequence.sync();
        generateInput(1, precision);
        generateMask(1, 1);
        ::memset(Query->writeMap<float>(), 0, Query->getInfo()->size * sizeof(float));
        ::memset(Key->writeMap<float>(), 0, Key->getInfo()->size * sizeof(float));
        for (int step = 0; step < 17; ++step) {
            if (step == 8) {
                for (const auto& meta : {baseMeta, planMeta}) {
                    auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
                    const int start = sequence.currentLength - 40;
                    sequence.erase(start, 5);
                    sequence.erase(start + 22, 18);
                }
                planSequence.capacity = 4096;
            }
            values = Value->writeMap<float>();
            for (int i = 0; i < KvNumHead * HeadDim; ++i) {
                values[i] = 200 + step;
            }
            baseSequence.setAppend(1);
            planSequence.setAppend(1);
            if (!readAttentionOutput(baseMod, {Query, Key, Value, Mask}, expected) ||
                !readAttentionOutput(planMod, {Query, Key, Value, Mask}, actual)) {
                return false;
            }
            baseSequence.sync();
            planSequence.sync();
            for (float value : actual) {
                if (!std::isfinite(value)) {
                    return false;
                }
            }
            if (!compareAttentionOutputs(expected, actual, precision == 2 ? 0.05f : 0.001f,
                                         "attention_capacity_decode_reserve")) {
                return false;
            }
        }
        return true;
    }
};
MNNTestSuiteRegister(AttentionCapacityTest, "op/attention_capacity");

class AttentionPrefixCachePartialLoadTest : public AttentionTest {
public:
    virtual bool run(int precision) {
        if (MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_OPENCL &&
            MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_METAL) {
            return true;
        }
        OpenCLBufferScope clBufferScope;
        const int seqLen = 8;
        // Claiming more rows than the file holds is a caller error, covered by attention_prefix_cache_failure.
        const int diskLen = seqLen / 2;
        AttentionPrefixCacheFiles files("attention_partial_load");
        if (!MNNCreateDir(kAttentionPrefixCacheDir)) {
            return false;
        }
        size_t fullBytes = (size_t)KvNumHead * HeadDim * seqLen * prefixCacheBytesPerElement();
        if (!files.resize(".k", fullBytes / 2) || !files.resize(".v", fullBytes / 2)) {
            return false;
        }

        srand(2024);
        generateInput(seqLen, precision);
        generateMask(seqLen, seqLen);
        VARPS inputs{Query, Key, Value, Mask};
        std::vector<float> expected;
        {
            auto baselineMeta = MNN::makeSequenceContext();
            auto& baselineSequence = *baselineMeta->get<MNN::SequenceStatePolicy>();
            baselineSequence.setAppend(seqLen);
            auto baseline = _makeAttentionModule(8, false, true, 1, baselineMeta);
            if (!baseline || !readAttentionOutput(baseline, inputs, expected)) {
                return false;
            }
        }

        auto meta = MNN::makeSequenceContext();
        auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
        sequence.setAppend(seqLen);
        sequence.prefixFileName = files.name;
        sequence.prefixAction = SequenceStatePolicy::PrefixAction::Load;
        sequence.prefixLength = diskLen;
        sequence.layerCount = 1;
        sequence.prefixSessionId = 1;
        auto module = _makeAttentionModule(8, false, true, 1, meta, kAttentionPrefixCacheDir);
        std::vector<float> actual;
        if (!module || !readAttentionOutput(module, inputs, actual)) {
            return false;
        }
        // Disk KV uses staged fp16-accumulator kernels, so it drifts more from the fused in-memory baseline.
        float tolerance = _opExprDiffThreshold(precision);
        if (MNNTestSuite::get()->pStaus.forwardType == MNN_FORWARD_METAL &&
            precision != (int)MNN::BackendConfig::Precision_High) {
            tolerance = 0.1f;
        }
        return compareAttentionOutputs(expected, actual, tolerance, "partial prefix load");
    }
};
MNNTestSuiteRegister(AttentionPrefixCachePartialLoadTest, "op/attention_prefix_cache_partial_load");

class AttentionPrefixCacheContinuousSessionTest : public AttentionTest {
public:
    virtual bool run(int precision) {
        if (MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_OPENCL &&
            MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_METAL) {
            return true;
        }
        OpenCLBufferScope clBufferScope;
        const int seqLen = 8;
        AttentionPrefixCacheFiles files("attention_continuous_session");

        srand(2024);
        generateInput(seqLen, precision);
        generateMask(seqLen, seqLen);
        VARPS prefixInputs{Query, Key, Value, Mask};
        srand(2025);
        generateInput(seqLen, precision);
        generateMask(seqLen, seqLen);
        VARPS suffixInputs{Query, Key, Value, Mask};

        std::vector<float> expected;
        {
            auto baselineMeta = MNN::makeSequenceContext();
            auto& baselineSequence = *baselineMeta->get<MNN::SequenceStatePolicy>();
            auto baseline = _makeAttentionModule(8, false, true, 1, baselineMeta);
            std::vector<float> ignored;
            baselineSequence.setAppend(seqLen);
            if (!baseline || !readAttentionOutput(baseline, prefixInputs, ignored)) {
                return false;
            }
            baselineSequence.sync();
            baselineSequence.setAppend(seqLen);
            if (!readAttentionOutput(baseline, suffixInputs, expected)) {
                return false;
            }
        }

        auto meta = MNN::makeSequenceContext();
        auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
        sequence.setAppend(seqLen);
        sequence.prefixFileName = files.name;
        sequence.prefixAction = SequenceStatePolicy::PrefixAction::Save;
        sequence.layerCount = 1;
        sequence.prefixSessionId = 1;
        auto module = _makeAttentionModule(8, false, true, 1, meta, kAttentionPrefixCacheDir);
        std::vector<float> ignored;
        if (!module || !readAttentionOutput(module, prefixInputs, ignored)) {
            return false;
        }
        sequence.sync();

        sequence.currentLength = 0;
        sequence.setAppend(seqLen);
        sequence.prefixFileName = files.name;
        sequence.prefixAction = SequenceStatePolicy::PrefixAction::Load;
        sequence.prefixLength = seqLen;
        sequence.layerIndex = 0;
        ++sequence.prefixSessionId;
        std::vector<float> actual;
        if (!readAttentionOutput(module, suffixInputs, actual)) {
            return false;
        }
        float tolerance = _opExprDiffThreshold(precision);
        if (MNNTestSuite::get()->pStaus.forwardType == MNN_FORWARD_METAL &&
            precision != (int)MNN::BackendConfig::Precision_High) {
            tolerance = 0.1f;
        }
        return compareAttentionOutputs(expected, actual, tolerance, "continuous prefix session");
    }
};
MNNTestSuiteRegister(AttentionPrefixCacheContinuousSessionTest, "op/attention_prefix_cache_continuous_session");

// A prefix flag flip skips resize, so the plan key and K/V quant widths must follow the KV storage mode.
// Otherwise int8 rows are written where the next reader decodes float.
class AttentionPrefixCacheModeSwitchTest : public AttentionTest {
protected:
    bool runMode(int attentionMode, int precision, float tolerance, bool startDisk) {
        const int seqLen = 8;
        const std::string suffix = std::to_string(attentionMode) + (startDisk ? "_d" : "_m");
        AttentionPrefixCacheFiles files("attention_mode_switch_" + suffix);
        AttentionPrefixCacheFiles refFiles("attention_mode_ref_" + suffix);
        srand(2024);
        generateInput(seqLen, precision);
        generateMask(seqLen, seqLen);
        VARPS inputs{Query, Key, Value, Mask};

        std::vector<float> memRef;
        {
            auto meta = MNN::makeSequenceContext();
            auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
            sequence.setAppend(seqLen);
            auto module = _makeAttentionModule(attentionMode, false, true, 1, meta);
            if (!module || !readAttentionOutput(module, inputs, memRef)) {
                return false;
            }
        }
        // The continuation stays on disk so the readback reference shares its float layout.
        std::vector<float> diskRef, diskSeqRef;
        {
            auto meta = MNN::makeSequenceContext();
            auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
            sequence.setAppend(seqLen);
            sequence.prefixFileName = refFiles.name;
            sequence.prefixAction = SequenceStatePolicy::PrefixAction::Save;
            sequence.layerCount = 1;
            sequence.prefixSessionId = 1;
            auto module = _makeAttentionModule(attentionMode, false, true, 1, meta, kAttentionPrefixCacheDir);
            if (!module || !readAttentionOutput(module, inputs, diskRef)) {
                return false;
            }
            sequence.sync();
            sequence.setAppend(seqLen);
            sequence.prefixAction = SequenceStatePolicy::PrefixAction::None;
            if (!readAttentionOutput(module, inputs, diskSeqRef)) {
                return false;
            }
        }

        auto meta = MNN::makeSequenceContext();
        auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
        sequence.layerCount = 1;
        sequence.prefixSessionId = 1;
        auto module = _makeAttentionModule(attentionMode, false, true, 1, meta, kAttentionPrefixCacheDir);
        if (!module) {
            return false;
        }
        std::vector<float> phaseOut[3];
        for (int phase = 0; phase < 3; ++phase) {
            const bool disk = (phase % 2 == 0) == startDisk;
            // previous == remove forces a fresh alloc, so the storage mode is re-decided each phase.
            sequence.currentLength = phase == 0 ? 0 : seqLen;
            sequence.erase(0, sequence.currentLength);
            sequence.setAppend(seqLen);
            sequence.prefixFileName = disk ? files.name : "";
            sequence.prefixAction = disk ? SequenceStatePolicy::PrefixAction::Save : SequenceStatePolicy::PrefixAction::None;
            if (!readAttentionOutput(module, inputs, phaseOut[phase])) {
                MNN_ERROR("mode switch mode=%d phase %d forward failed\n", attentionMode, phase);
                return false;
            }
            sequence.sync();
        }
        for (int phase = 0; phase < 3; ++phase) {
            const bool disk = (phase % 2 == 0) == startDisk;
            // Memory phases must match exactly: that is what catches a quant flag left behind by the switch.
            if (!compareAttentionOutputs(disk ? diskRef : memRef, phaseOut[phase],
                                         disk ? tolerance : 1e-5f,
                                         disk ? "mode switch disk" : "mode switch memory")) {
                return false;
            }
        }
        if (!compareAttentionOutputs(phaseOut[0], phaseOut[2], 1e-5f, "mode switch layout restored")) {
            return false;
        }

        // Cross-instance readback only matches if the writer's row widths dropped quantization.
        auto readMeta = MNN::makeSequenceContext();
        auto& readSequence = *readMeta->get<MNN::SequenceStatePolicy>();
        readSequence.setAppend(seqLen);
        readSequence.prefixFileName = files.name;
        readSequence.prefixAction = SequenceStatePolicy::PrefixAction::Load;
        readSequence.prefixLength = seqLen;
        readSequence.layerCount = 1;
        readSequence.prefixSessionId = 2;
        auto reader = _makeAttentionModule(attentionMode, false, true, 1, readMeta, kAttentionPrefixCacheDir);
        std::vector<float> readBack;
        if (!reader || !readAttentionOutput(reader, inputs, readBack)) {
            MNN_ERROR("mode switch mode=%d cross-instance read failed\n", attentionMode);
            return false;
        }
        return compareAttentionOutputs(diskSeqRef, readBack, tolerance, "mode switch readback");
    }

public:
    virtual bool run(int precision) {
        auto forwardType = MNNTestSuite::get()->pStaus.forwardType;
        if (forwardType != MNN_FORWARD_OPENCL && forwardType != MNN_FORWARD_METAL) {
            return true;
        }
        OpenCLBufferScope clBufferScope;
        if (!MNNCreateDir(kAttentionPrefixCacheDir)) {
            return false;
        }
        float tolerance = _opExprDiffThreshold(precision);
        if (forwardType == MNN_FORWARD_METAL && precision != (int)MNN::BackendConfig::Precision_High) {
            tolerance = 0.1f;
        }
        // Exercise float and int8 K/V in both directions. E4M3 runs in metal/fp8/prefix_switch.
        for (int mode : {8, 10}) {
            for (bool startDisk : {false, true}) {
                if (!runMode(mode, precision, tolerance, startDisk)) {
                    MNN_ERROR("mode switch failed at attention mode %d, startDisk=%d\n", mode, (int)startDisk);
                    return false;
                }
            }
        }
        return true;
    }
};
MNNTestSuiteRegister(AttentionPrefixCacheModeSwitchTest, "op/attention_prefix_cache_mode_switch");

#ifndef _WIN32
static int countOpenFds() {
#ifdef MNN_BUILD_FOR_IOS
    // The iOS app sandbox denies directory access to /dev/fd.
    const int limit = getdtablesize();
    int count = 0;
    for (int fd = 0; fd < limit; ++fd) {
        if (fcntl(fd, F_GETFD) != -1) {
            ++count;
        }
    }
    return count;
#else
    auto dir = opendir("/dev/fd");
    if (dir == nullptr) {
        return -1;
    }
    int count = 0;
    while (auto entry = readdir(dir)) {
        if (entry->d_name[0] != '.') {
            ++count;
        }
    }
    closedir(dir);
    return count;
#endif
}

static std::vector<std::string> listDirEntries(const std::string& path) {
    std::vector<std::string> names;
    auto dir = opendir(path.c_str());
    if (dir == nullptr) {
        return names;
    }
    while (auto entry = readdir(dir)) {
        if (entry->d_name[0] != '.') {
            names.emplace_back(entry->d_name);
        }
    }
    closedir(dir);
    return names;
}

// Disk prefix failures must return an error, not crash, leak descriptors or leave temp files behind.
static const char* const kAttentionFailureDir = "prefixcache_failure";

class AttentionPrefixCacheFailureTest : public AttentionTest {
    static bool expectForwardFailure(const std::shared_ptr<Module>& module, const VARPS& inputs, const char* tag) {
        std::vector<float> output;
        if (readAttentionOutput(module, inputs, output)) {
            MNN_ERROR("%s: forward succeeded on an unusable prefix cache\n", tag);
            return false;
        }
        return true;
    }
    // Temporary live-cache files are named after the manager address and must die with their owner.
    static bool checkDirContents(const std::vector<std::string>& expected, const char* tag) {
        for (const auto& name : listDirEntries(kAttentionFailureDir)) {
            if (std::find(expected.begin(), expected.end(), name) == expected.end()) {
                MNN_ERROR("%s: unexpected file left in prefix dir: %s\n", tag, name.c_str());
                return false;
            }
        }
        for (const auto& name : expected) {
            if (!MNNFileExist(MNNFilePathConcat(kAttentionFailureDir, name).c_str())) {
                MNN_ERROR("%s: retained prefix file was deleted: %s\n", tag, name.c_str());
                return false;
            }
        }
        return true;
    }
    static std::vector<std::string> prefixPair(const AttentionPrefixCacheFiles& files) {
        return {files.baseName(".k"), files.baseName(".v")};
    }

public:
    virtual bool run(int precision) {
        if (MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_METAL) {
            return true;
        }
        if (!MNNCreateDir(kAttentionFailureDir)) {
            return false;
        }
        for (const auto& name : listDirEntries(kAttentionFailureDir)) {
            ::remove(MNNFilePathConcat(kAttentionFailureDir, name).c_str());
        }
        const int seqLen = 8;
        srand(2024);
        generateInput(seqLen, precision);
        generateMask(seqLen, seqLen);
        VARPS inputs{Query, Key, Value, Mask};

        {
            AttentionPrefixCacheFiles files("attention_missing", kAttentionFailureDir);
            auto meta = MNN::makeSequenceContext();
            auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
            sequence.setAppend(seqLen);
            sequence.prefixFileName = files.name;
            sequence.prefixAction = SequenceStatePolicy::PrefixAction::Load;
            sequence.prefixLength = seqLen;
            sequence.layerCount = 1;
            {
                auto module = _makeAttentionModule(8, false, true, 1, meta, kAttentionFailureDir);
                if (!module || !expectForwardFailure(module, inputs, "missing prefix")) {
                    return false;
                }
            }
            if (!checkDirContents({}, "missing prefix")) {
                return false;
            }
        }
        {
            AttentionPrefixCacheFiles files("attention_truncated", kAttentionFailureDir);
            size_t rowBytes = (size_t)KvNumHead * HeadDim * prefixCacheBytesPerElement();
            if (!files.resize(".k", rowBytes * (seqLen / 2)) || !files.resize(".v", rowBytes * (seqLen / 2))) {
                return false;
            }
            auto meta = MNN::makeSequenceContext();
            auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
            sequence.setAppend(seqLen);
            sequence.prefixFileName = files.name;
            sequence.prefixAction = SequenceStatePolicy::PrefixAction::Load;
            sequence.prefixLength = seqLen;
            sequence.layerCount = 1;
            {
                auto module = _makeAttentionModule(8, false, true, 1, meta, kAttentionFailureDir);
                if (!module || !expectForwardFailure(module, inputs, "truncated prefix")) {
                    return false;
                }
            }
            if (!checkDirContents(prefixPair(files), "truncated prefix")) {
                return false;
            }
        }
        // The old mapping is already gone when expansion fails, so a pending reserve compaction must not run.
        // RLIMIT_FSIZE forces the failure deterministically instead of waiting for OOM.
        {
            AttentionPrefixCacheFiles files("attention_expand_fail", kAttentionFailureDir);
            auto meta = MNN::makeSequenceContext();
            auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
            sequence.setAppend(seqLen);
            sequence.prefixFileName = files.name;
            sequence.prefixAction = SequenceStatePolicy::PrefixAction::Save;
            sequence.layerCount = 1;
            {
                auto module = _makeAttentionModule(8, false, true, 1, meta, kAttentionFailureDir);
                std::vector<float> output;
                if (!module || !readAttentionOutput(module, inputs, output)) {
                    return false;
                }
                sequence.sync();
                const int growLen = 512;
                srand(2025);
                generateInput(growLen, precision);
                generateMask(growLen, growLen);
                VARPS growInputs{Query, Key, Value, Mask};
                sequence.setAppend(growLen);
                // Compact retained rows before appending the larger block.
                sequence.erase(0, 2);
                sequence.erase(6, seqLen - 6);
                sequence.prefixAction = SequenceStatePolicy::PrefixAction::None;

                struct rlimit oldLimit;
                if (getrlimit(RLIMIT_FSIZE, &oldLimit) != 0) {
                    return false;
                }
                auto oldHandler = signal(SIGXFSZ, SIG_IGN);
                struct rlimit cap = oldLimit;
                cap.rlim_cur = 64 * 1024; // above the live cache, below the expansion
                bool capped = setrlimit(RLIMIT_FSIZE, &cap) == 0;
                bool failed = capped && expectForwardFailure(module, growInputs, "failed expansion");
                setrlimit(RLIMIT_FSIZE, &oldLimit);
                signal(SIGXFSZ, oldHandler);
                if (!failed) {
                    MNN_ERROR("failed expansion: could not cap file size or forward survived\n");
                    return false;
                }
            }
            if (!checkDirContents(prefixPair(files), "failed expansion")) {
                return false;
            }
        }
        // A retain flag outliving its prefix cleanup keeps later reads' temp files and descriptors alive.
        {
            AttentionPrefixCacheFiles files("attention_cycles", kAttentionFailureDir);
            auto meta = MNN::makeSequenceContext();
            auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
            sequence.layerCount = 1;
            {
                auto module = _makeAttentionModule(8, false, true, 1, meta, kAttentionFailureDir);
                if (!module) {
                    return false;
                }
                auto cycle = [&](int sessionId) -> bool {
                    std::vector<float> output;
                    sequence.currentLength = 0;
                    sequence.clearErases();
                    sequence.setAppend(seqLen);
                    sequence.prefixFileName = files.name;
                    sequence.prefixAction = SequenceStatePolicy::PrefixAction::Save;
                    sequence.prefixSessionId = sessionId;
                    if (!readAttentionOutput(module, inputs, output)) {
                        return false;
                    }
                    sequence.sync();
                    sequence.currentLength = 0;
                    sequence.clearErases();
                    sequence.setAppend(seqLen);
                    sequence.prefixAction = SequenceStatePolicy::PrefixAction::Load;
                    sequence.prefixLength = seqLen;
                    sequence.layerIndex = 0;
                    if (!readAttentionOutput(module, inputs, output)) {
                        return false;
                    }
                    sequence.sync();
                    sequence.erase(0, sequence.currentLength);
                    sequence.setAppend(seqLen);
                    sequence.prefixFileName = "";
                    sequence.prefixAction = SequenceStatePolicy::PrefixAction::None;
                    sequence.prefixLength = 0;
                    return readAttentionOutput(module, inputs, output);
                };
                if (!cycle(1)) { // warm-up: lazy pipeline / allocator init is not a leak
                    MNN_ERROR("prefix cycle warm-up failed\n");
                    return false;
                }
                const int fdBefore = countOpenFds();
                for (int i = 0; i < 4; ++i) {
                    if (!cycle(2 + i)) {
                        MNN_ERROR("prefix cycle %d failed\n", i);
                        return false;
                    }
                }
                const int fdAfter = countOpenFds();
                if (fdBefore < 0 || fdAfter > fdBefore) {
                    MNN_ERROR("prefix cycles leaked descriptors: %d -> %d\n", fdBefore, fdAfter);
                    return false;
                }
            }
            if (!checkDirContents(prefixPair(files), "prefix cycles")) {
                return false;
            }
        }
        return true;
    }
};
MNNTestSuiteRegister(AttentionPrefixCacheFailureTest, "op/attention_prefix_cache_failure");
#endif // !_WIN32

// Non-causal attention with kv_cache=false driven by an explicit mask -- the shape a
// ViT / vision-encoder export emits. AttentionTest's unit test 3 pairs kv_cache=false
// with *no* mask input, so this combination was previously uncovered. Covers the dense
// all-visible / causal / block-diagonal-window forms at mask rank 3 and 4, plus the
// rank-1 bidirectional sentinel that replaces the dense all-zero mask.
class AttentionNoCacheMaskTest : public MNNTestCase {
public:
    virtual bool run(int precision) {
        const float tol = (precision == 2) ? 0.05f : 0.01f;
        bool pass = true;
        for (int seqLen : {64, 660}) {
            float vis3 = maxRelError(seqLen, 12, 12, 64, 3, kAllVisibleDense);
            float vis4 = maxRelError(seqLen, 12, 12, 64, 4, kAllVisibleDense);
            float row3 = maxRelError(seqLen, 12, 12, 64, 3, kCausalDense);
            float row4 = maxRelError(seqLen, 12, 12, 64, 4, kCausalDense);
            float win3 = maxRelError(seqLen, 12, 12, 64, 3, kWindowBlockDense);
            // maskRank is ignored for the sentinel: it is rank-1 by definition.
            float bid3 = maxRelError(seqLen, 12, 12, 64, 3, kBidirectionalSentinel);
            MNN_PRINT(
                "[attention_nocache_mask] seq=%4d allvisible(3d/4d)=%.6f/%.6f rowvarying(3d/4d)=%.6f/%.6f "
                "window(3d)=%.6f bidir_sentinel=%.6f (tol %.3f)\n",
                seqLen, vis3, vis4, row3, row4, win3, bid3, tol);
            if (!(vis3 < tol) || !(vis4 < tol) || !(row3 < tol) || !(row4 < tol) || !(win3 < tol) || !(bid3 < tol)) {
                pass = false;
            }
        }
        // DFlash queries a short block against the prompt and the block together.
        if (MNNTestSuite::get()->pStaus.forwardType == MNN_FORWARD_CPU) {
            for (int kvLen : {17, 54, 129}) {
                const auto dense = maxRelError(16, 16, 4, 128, 4, kAllVisibleDense, kvLen);
                const auto bidir = maxRelError(16, 16, 4, 128, 1, kBidirectionalSentinel, kvLen);
                MNN_PRINT("[attention_nocache_mask] q=16 kv=%d dense=%g sentinel=%g\n", kvLen, dense, bidir);
                pass = pass && dense < tol && bidir < tol;
            }
        }
        const auto biased = maxRelError(64, 8, 2, 256, 4, kBiasedWindow);
        MNN_PRINT("[attention_nocache_mask] GQA biased window max_rel=%g\n", biased);
        return pass && biased < tol;
    }

private:
    // The first three are dense per-element masks; the last is the bidirectional
    // sentinel (core/AttentionCommon.hpp) that vision encoders use instead of
    // materialising a seq*seq block of zeros.
    //   kAllVisibleDense       all-zero ADD mask, i.e. full bidirectional attention
    //   kCausalDense           causal ADD mask, which only matches if the kernel reads
    //                          the mask row belonging to each query
    //   kWindowBlockDense      block-diagonal -- the Qwen2.5-VL window pattern, where
    //                          every row attends only its own block. Exercises the
    //                          mask-add path with whole masked tiles.
    //   kBidirectionalSentinel rank-1 one-element sentinel. Must be numerically
    //                          indistinguishable from kAllVisibleDense: adding zero is
    //                          a no-op, so the sentinel may only remove work. If this
    //                          case diverges while kAllVisibleDense passes, a backend
    //                          has read the sentinel as causal.
    enum MaskKind { kAllVisibleDense, kCausalDense, kWindowBlockDense, kBidirectionalSentinel, kBiasedWindow };
    static float attentionBias(int i, int j) { return float((i + 3 * j) % 7 - 3) * 0.5f; }
    // maskRank: 3 = [1,q,kv], 4 = [1,1,q,kv]. The no-mask form is covered by
    // AttentionTest unit test 3; CPUAttention does not support it yet.
    static float maxRelError(int seqLen, int numHead, int kvNumHead, int headDim, int maskRank, MaskKind maskKind,
                             int kvLen = 0) {
        if (kvLen == 0) {
            kvLen = seqLen;
        }
        const int group = numHead / kvNumHead;
        const float scale = 1.0f / sqrtf((float)headDim);
        const float kMaskNegative = -1e9f;
        const int blockSize = std::max(4, seqLen / 4);
        const bool window = maskKind == kWindowBlockDense || maskKind == kBiasedWindow;

        uint32_t state = 12345;
        auto next = [&state]() {
            state = state * 1103515245u + 12345u;
            return (float)((state >> 16) % 2000) / 1000.0f - 1.0f;
        };

        auto Q = _Input({1, seqLen, numHead, headDim}, NCHW, halide_type_of<float>());
        auto K = _Input({1, kvLen, kvNumHead, headDim}, NCHW, halide_type_of<float>());
        auto V = _Input({1, kvLen, kvNumHead, headDim}, NCHW, halide_type_of<float>());

        std::vector<float> q(seqLen * numHead * headDim), k(kvLen * kvNumHead * headDim),
            v(kvLen * kvNumHead * headDim);
        for (auto& x : q)
            x = next();
        for (auto& x : k)
            x = next();
        for (auto& x : v)
            x = next();
        ::memcpy(Q->writeMap<float>(), q.data(), q.size() * sizeof(float));
        ::memcpy(K->writeMap<float>(), k.data(), k.size() * sizeof(float));
        ::memcpy(V->writeMap<float>(), v.data(), v.size() * sizeof(float));

        std::shared_ptr<MNN::OpT> attention(new MNN::OpT);
        attention->type = MNN::OpType_Attention;
        attention->main.type = MNN::OpParameter_AttentionParam;
        attention->main.value = new MNN::AttentionParamT;
        attention->main.AsAttentionParam()->kv_cache = false;

        VARP Output;
        {
            VARP Mask;
            if (kBidirectionalSentinel == maskKind) {
                // Rank-1 one-element sentinel; classified by shape, so the value is
                // conventional only (core/AttentionCommon.hpp).
                Mask = _Input({1}, NCHW, halide_type_of<float>());
                Mask->writeMap<float>()[0] = MNN::kAttentionMaskBidirectional;
            } else {
                Mask = (3 == maskRank) ? _Input({1, seqLen, kvLen}, NCHW, halide_type_of<float>())
                                       : _Input({1, 1, seqLen, kvLen}, NCHW, halide_type_of<float>());
                auto maskPtr = Mask->writeMap<float>();
                for (int i = 0; i < seqLen; ++i) {
                    for (int j = 0; j < kvLen; ++j) {
                        const bool masked = (kCausalDense == maskKind && j > i) ||
                                            (window && j / blockSize != i / blockSize);
                        maskPtr[i * kvLen + j] = masked ? kMaskNegative : maskKind == kBiasedWindow ? attentionBias(i, j) : 0.f;
                    }
                }
            }
            Output = Variable::create(Expr::create(attention.get(), {Q, K, V, Mask}));
        }
        auto got = Output->readMap<float>();
        if (nullptr == got) {
            MNN_ERROR("attention_nocache_mask: failed to map output\n");
            return std::numeric_limits<float>::max();
        }

        std::vector<float> scores(kvLen);
        float maxRel = 0.0f;
        for (int h = 0; h < numHead; ++h) {
            const int kvh = h / group;
            for (int i = 0; i < seqLen; ++i) {
                // Visible key range for query i. scores[] is indexed by absolute key
                // position, so a non-zero kBegin needs no renumbering.
                const int kBegin = window ? (i / blockSize) * blockSize : 0;
                const int kEnd   = (kCausalDense == maskKind)      ? (i + 1)
                                 : window ? std::min((i / blockSize + 1) * blockSize, kvLen)
                                                                   : kvLen;
                float maxScore = -std::numeric_limits<float>::max();
                for (int j = kBegin; j < kEnd; ++j) {
                    float dot = 0.0f;
                    for (int d = 0; d < headDim; ++d) {
                        dot += q[(i * numHead + h) * headDim + d] * k[(j * kvNumHead + kvh) * headDim + d];
                    }
                    scores[j] = dot * scale + (maskKind == kBiasedWindow ? attentionBias(i, j) : 0.f);
                    maxScore = std::max(maxScore, scores[j]);
                }
                float sum = 0.0f;
                for (int j = kBegin; j < kEnd; ++j) {
                    scores[j] = expf(scores[j] - maxScore);
                    sum += scores[j];
                }
                for (int d = 0; d < headDim; ++d) {
                    float acc = 0.0f;
                    for (int j = kBegin; j < kEnd; ++j) {
                        acc += scores[j] * v[(j * kvNumHead + kvh) * headDim + d];
                    }
                    acc /= sum;
                    float out = got[(i * numHead + h) * headDim + d];
                    float denom = std::max(fabsf(acc), 0.05f);
                    if (!std::isfinite(out)) return std::numeric_limits<float>::infinity();
                    maxRel = std::max(maxRel, fabsf(out - acc) / denom);
                }
            }
        }
        return maxRel;
    }
};

MNNTestSuiteRegister(AttentionNoCacheMaskTest, "op/attention_nocache_mask");

// The bidirectional sentinel against a kv_cache=true Attention op.
//
// AttentionNoCacheMaskTest cannot cover this: with kv_cache=false a backend that
// ignores the sentinel entirely still produces the right answer, because no mask key
// gets compiled at all. The interesting failure is a backend that has a *default*
// causal mask for kv-cache ops and fails to suppress it -- on Metal that is
// DEFAULT_MASK, emitted by compilerShader whenever a kv-cache op carries no
// per-element mask. So this test runs identical Q/K/V through the causal sentinel and
// the bidirectional sentinel and requires the two outputs to be separable, then checks
// the bidirectional one against an unmasked golden. A leaked causal default shows up
// as sep == 0.
//
// attentionMode is swept because 8 turns on the flash-attention path, which reaches the
// mask classification by a different route than the plain path.
class AttentionCacheBidirectionalTest : public MNNTestCase {
public:
    virtual bool run(int precision) {
        const float tol = (precision == 2) ? 0.05f : 0.01f;
        bool pass = true;
        for (int attentionMode : {0, 8}) {
            for (int seqLen : {16, 64}) {
                std::vector<float> bidir, causal;
                float errBidir = runOne(seqLen, 8, 4, 64, attentionMode, true, bidir);
                runOne(seqLen, 8, 4, 64, attentionMode, false, causal);
                // Relative distance between the two outputs. Zero means the backend
                // applied the same mask both times, i.e. it ignored the sentinel.
                float sep = 0.0f;
                for (size_t i = 0; i < bidir.size() && i < causal.size(); ++i) {
                    float denom = std::max(fabsf(causal[i]), 0.05f);
                    sep = std::max(sep, fabsf(bidir[i] - causal[i]) / denom);
                }
                MNN_PRINT(
                    "[attention_cache_bidirectional] mode=%d seq=%3d bidir_err=%.6f sep_from_causal=%.6f (tol %.3f)\n",
                    attentionMode, seqLen, errBidir, sep, tol);
                if (!(errBidir < tol) || !(sep > tol)) {
                    MNN_ERROR("attention_cache_bidirectional: mode=%d seq=%d bidir_err=%.6f sep=%.6f\n", attentionMode,
                              seqLen, errBidir, sep);
                    pass = false;
                }
            }
        }
        return pass;
    }

private:
    // Runs one prefill of seqLen tokens through a kv_cache=true Attention op and
    // returns the max relative error against an *unmasked* golden (every query attends
    // every key), filling `out` with the op's output. `bidirectional` selects which
    // sentinel to feed.
    static float runOne(int seqLen, int numHead, int kvNumHead, int headDim, int attentionMode, bool bidirectional,
                        std::vector<float>& out) {
        const int group = numHead / kvNumHead;
        const float scale = 1.0f / sqrtf((float)headDim);

        uint32_t state = 987654321u;
        auto next = [&state]() {
            state = state * 1103515245u + 12345u;
            return (float)((state >> 16) % 2000) / 1000.0f - 1.0f;
        };
        std::vector<float> q(seqLen * numHead * headDim), k(seqLen * kvNumHead * headDim),
            v(seqLen * kvNumHead * headDim);
        for (auto& x : q)
            x = next();
        for (auto& x : k)
            x = next();
        for (auto& x : v)
            x = next();

        auto Q = _Input({1, seqLen, numHead, headDim}, NCHW, halide_type_of<float>());
        auto K = _Input({1, seqLen, kvNumHead, headDim}, NCHW, halide_type_of<float>());
        auto V = _Input({1, seqLen, kvNumHead, headDim}, NCHW, halide_type_of<float>());
        ::memcpy(Q->writeMap<float>(), q.data(), q.size() * sizeof(float));
        ::memcpy(K->writeMap<float>(), k.data(), k.size() * sizeof(float));
        ::memcpy(V->writeMap<float>(), v.data(), v.size() * sizeof(float));

        VARP Mask;
        if (bidirectional) {
            Mask = _Input({1}, NCHW, halide_type_of<float>());
            Mask->writeMap<float>()[0] = MNN::kAttentionMaskBidirectional;
        } else {
            Mask = _Input({}, NCHW, halide_type_of<float>());
            Mask->writeMap<float>()[0] = MNN::kAttentionMaskCausal;
        }

        auto attn = _makeAttentionModule(attentionMode);
        if (attn == nullptr) {
            MNN_ERROR("attention_cache_bidirectional: failed to build module\n");
            return std::numeric_limits<float>::max();
        }
        attentionSequence().currentLength = 0;
        attentionSequence().clearErases();
        attentionSequence().setAppend(seqLen);
        auto outputs = attn->onForward({Q, K, V, Mask});
        if (outputs.empty() || !outputs[0].get()) {
            MNN_ERROR("attention_cache_bidirectional: forward failed\n");
            return std::numeric_limits<float>::max();
        }
        attentionSequence().sync();

        auto logical = _Convert(outputs[0], NCHW);
        const float* got = logical->readMap<float>();
        if (nullptr == got) {
            MNN_ERROR("attention_cache_bidirectional: failed to map output\n");
            return std::numeric_limits<float>::max();
        }
        out.assign(got, got + (size_t)seqLen * numHead * headDim);

        std::vector<float> scores(seqLen);
        float maxRel = 0.0f;
        for (int h = 0; h < numHead; ++h) {
            const int kvh = h / group;
            for (int i = 0; i < seqLen; ++i) {
                float maxScore = -std::numeric_limits<float>::max();
                for (int j = 0; j < seqLen; ++j) {
                    float dot = 0.0f;
                    for (int d = 0; d < headDim; ++d) {
                        dot += q[(i * numHead + h) * headDim + d] * k[(j * kvNumHead + kvh) * headDim + d];
                    }
                    scores[j] = dot * scale;
                    maxScore = std::max(maxScore, scores[j]);
                }
                float sum = 0.0f;
                for (int j = 0; j < seqLen; ++j) {
                    scores[j] = expf(scores[j] - maxScore);
                    sum += scores[j];
                }
                for (int d = 0; d < headDim; ++d) {
                    float acc = 0.0f;
                    for (int j = 0; j < seqLen; ++j) {
                        acc += scores[j] * v[(j * kvNumHead + kvh) * headDim + d];
                    }
                    acc /= sum;
                    float denom = std::max(fabsf(acc), 0.05f);
                    maxRel = std::max(maxRel, fabsf(out[(i * numHead + h) * headDim + d] - acc) / denom);
                }
            }
        }
        return maxRel;
    }
};

MNNTestSuiteRegister(AttentionCacheBidirectionalTest, "op/attention_cache_bidirectional");

// ---- Wide KV-block / chunked V-cache boundary coverage ----------------------------------------
//
// Decode-phase flash attention derives its logical KV block width and the physical V-cache chunk
// size from the thread count and quant mode (CPUAttention.cpp:468-481 and
// CPUKVCache.hpp). A logical block that indexes a differently-chunked physical
// layout only reads wrong rows *past the first chunk*, so nothing is observable until kv grows
// past 64 / 256 / 2048. op/attention never decodes past kv=101, which is why the original
// occurrence of exactly this bug had to be caught by an llm_demo long-prompt canary.
//
// Input sensitivity is the other half of the problem. The shared generateRandTensor pattern
// (((i+j+k)%10)*0.002 in the fp16 tier) makes every logit nearly equal, so softmax over ~2050
// rows degenerates into a mean and one mis-addressed row moves the output by only ~1/2050 --
// far below diff_percent_threshold. Instead, K rows here are +-1 sign vectors from a
// deterministic hash and each decode query is an exact copy of one K row: QK peaks at
// HeadDim/sqrt(HeadDim) ~ 11.3 against ~+-1 elsewhere, so the output is ~93% of that single V
// row and reading the wrong row is an O(1) error.
static inline uint32_t _kvbHash(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t h = a * 2654435761u + b * 2246822519u + c * 3266489917u;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return h;
}

class AttentionKvBlockBoundaryTest : public AttentionTest {
protected:
    struct ShapeGuard {
        int n, kv, d;
        ShapeGuard() : n(NumHead), kv(KvNumHead), d(HeadDim) {}
        ~ShapeGuard() {
            NumHead = n;
            KvNumHead = kv;
            HeadDim = d;
        }
    };
    typedef std::vector<std::vector<std::vector<float>>> Tensor3;

    static Tensor3 genKeyRows(int len, int startId = 0) {
        Tensor3 k(len);
        for (int j = 0; j < len; ++j) {
            k[j].resize(KvNumHead);
            for (int h = 0; h < KvNumHead; ++h) {
                k[j][h].resize(HeadDim);
                for (int d = 0; d < HeadDim; ++d) {
                    k[j][h][d] = (_kvbHash((uint32_t)(startId + j), h, d) & 1u) ? 1.0f : -1.0f;
                }
            }
        }
        return k;
    }
    static Tensor3 genValueRows(int len) {
        Tensor3 v(len);
        for (int j = 0; j < len; ++j) {
            v[j].resize(KvNumHead);
            for (int h = 0; h < KvNumHead; ++h) {
                v[j][h].resize(HeadDim);
                for (int d = 0; d < HeadDim; ++d) {
                    v[j][h][d] = (float)(_kvbHash(j + 7919u, h + 31u, d) % 2001u) / 1000.0f - 1.0f;
                }
            }
        }
        return v;
    }
    // Small-amplitude queries for the prefill segment; its output is never checked, only the
    // resulting KV cache contents matter.
    static Tensor3 genPrefillQuery(int len) {
        Tensor3 q(len);
        for (int i = 0; i < len; ++i) {
            q[i].resize(NumHead);
            for (int h = 0; h < NumHead; ++h) {
                q[i][h].resize(HeadDim);
                for (int d = 0; d < HeadDim; ++d) {
                    q[i][h][d] = (float)(_kvbHash(i + 104729u, h, d) % 101u) * 0.002f - 0.1f;
                }
            }
        }
        return q;
    }
    // Decode query that peaks on kv row `target`.
    static Tensor3 genProbeQuery(const Tensor3& key, int target) {
        const int group = NumHead / KvNumHead;
        Tensor3 q(1);
        q[0].resize(NumHead);
        for (int h = 0; h < NumHead; ++h) {
            q[0][h] = key[target][h / group];
        }
        return q;
    }
    static Tensor3 sliceRow(const Tensor3& src, int row) {
        Tensor3 out(1);
        out[0] = src[row];
        return out;
    }
    static Tensor3 sliceHead(const Tensor3& src, int len) { return Tensor3(src.begin(), src.begin() + len); }
    static VARP scalarMask() {
        auto m = _Input({}, NCHW, halide_type_of<float>());
        m->writeMap<float>()[0] = 0.0f;
        return m;
    }
    // Probe positions chosen to land on and around every chunk / block boundary.
    static int probeTarget(int step, int kvLen) {
        static const int kProbes[] = {63, 64, 65, 255, 256, 257, 319, 320, 2047, 2048, 2049, 0};
        const int n = (int)(sizeof(kProbes) / sizeof(kProbes[0]));
        int t = kProbes[step % n];
        if (t >= kvLen) {
            t = kvLen - 1;
        }
        return t;
    }

    // float-KV configs: compare every decode step against the scalar fp32 reference.
    bool runAgainstReference(int hint, int numThread, int prefill, int steps, const char* tag) {
        const int total = prefill + steps;
        auto key = genKeyRows(total);
        auto value = genValueRows(total);
        auto pq = genPrefillQuery(prefill);
        auto prefillKey = sliceHead(key, prefill);
        auto prefillValue = sliceHead(value, prefill);

        std::shared_ptr<NaiveAttention> ref(new NaiveAttention);
        ref->appendHistory(prefillKey, prefillValue, prefill);

        attentionSequence().currentLength = 0;
        attentionSequence().clearErases();
        attentionSequence().setAppend(prefill);
        auto module = _makeAttentionModule(hint, false, false, numThread);
        {
            auto Qp = vector_to_var(pq);
            auto Kp = vector_to_var(prefillKey);
            auto Vp = vector_to_var(prefillValue);
            module->onForward({Qp, Kp, Vp, scalarMask()});
        }
        attentionSequence().sync();

        std::vector<std::vector<int>> noMask;
        for (int s = 0; s < steps; ++s) {
            const int kvLen = prefill + s + 1;
            auto q1 = genProbeQuery(key, probeTarget(s, kvLen));
            auto k1 = sliceRow(key, prefill + s);
            auto v1 = sliceRow(value, prefill + s);
            expected_result = ref->onExecute(q1, k1, v1, noMask, 1);
            attentionSequence().setAppend(1);
            Output = module->onForward({vector_to_var(q1), vector_to_var(k1), vector_to_var(v1), scalarMask()})[0];
            attentionSequence().sync();
            if (!compareResult(1)) {
                MNN_PRINT("Error: %s failed at decode step %d (kvLen=%d, probe=%d)\n", tag, s, kvLen,
                          probeTarget(s, kvLen));
                return false;
            }
        }
        return true;
    }

    // quant-KV configs: the scalar fp32 reference cannot model int8 KV error tightly, so compare
    // flash ON (wide block + chunked V) against flash OFF (single block) of the SAME quant mode.
    // Sound for quantMode 0/1 only -- quantMode 2 downgrades V to float when flash is off
    // (CPUAttention.cpp:188-190), which is a genuinely different numeric path.
    bool runFlashOnOffDiff(int quantMode, int numThread, int prefill, int steps, const char* tag) {
        const int total = prefill + steps;
        auto key = genKeyRows(total);
        auto value = genValueRows(total);
        auto pq = genPrefillQuery(prefill);
        auto prefillKey = sliceHead(key, prefill);
        auto prefillValue = sliceHead(value, prefill);
        const int outSize = NumHead * HeadDim;
        std::vector<std::vector<float>> captured(steps);

        for (int pass = 0; pass < 2; ++pass) {
            const int hint = (pass == 0 ? 0 : 8) + quantMode; // pass0 = flash off, pass1 = flash on
            attentionSequence().currentLength = 0;
            attentionSequence().clearErases();
            attentionSequence().setAppend(prefill);
            auto module = _makeAttentionModule(hint, false, false, numThread);
            {
                auto Qp = vector_to_var(pq);
                auto Kp = vector_to_var(prefillKey);
                auto Vp = vector_to_var(prefillValue);
                module->onForward({Qp, Kp, Vp, scalarMask()});
            }
            attentionSequence().sync();
            for (int s = 0; s < steps; ++s) {
                const int kvLen = prefill + s + 1;
                auto q1 = genProbeQuery(key, probeTarget(s, kvLen));
                auto k1 = sliceRow(key, prefill + s);
                auto v1 = sliceRow(value, prefill + s);
                attentionSequence().setAppend(1);
                auto out =
                    module->onForward({vector_to_var(q1), vector_to_var(k1), vector_to_var(v1), scalarMask()})[0];
                attentionSequence().sync();
                const float* ptr = out->readMap<float>();
                if (pass == 0) {
                    captured[s].assign(ptr, ptr + outSize);
                } else {
                    for (int i = 0; i < outSize; ++i) {
                        float diff = fabsf(ptr[i] - captured[s][i]);
                        float rel = fabsf(diff / (captured[s][i] == 0.f ? 1e-20f : captured[s][i]));
                        if (diff > diff_threshold && rel > diff_percent_threshold) {
                            MNN_PRINT(
                                "Error: %s flash-on/off mismatch at step %d (kvLen=%d), "
                                "elem %d: off=%f on=%f\n",
                                tag, s, kvLen, i, captured[s][i], ptr[i]);
                            return false;
                        }
                    }
                }
                out->unMap();
            }
        }
        return true;
    }

    static void writeTensor3(VARP var, const Tensor3& src) {
        float* ptr = var->writeMap<float>();
        for (int i = 0; i < src.size(); ++i) {
            for (int h = 0; h < src[i].size(); ++h) {
                ::memcpy(ptr, src[i][h].data(), src[i][h].size() * sizeof(float));
                ptr += src[i][h].size();
            }
        }
        var->unMap();
    }

    bool runMetalSplitKvReplay(int prefill, int steps, const char* tag) {
        const int total = prefill + steps;
        auto key = genKeyRows(total);
        auto value = genValueRows(total);
        auto pq = genPrefillQuery(prefill);
        auto prefillKey = sliceHead(key, prefill);
        auto prefillValue = sliceHead(value, prefill);
        std::shared_ptr<NaiveAttention> ref(new NaiveAttention);
        ref->appendHistory(prefillKey, prefillValue, prefill);

        auto meta = MNN::makeSequenceContext();
        auto& sequence = *meta->get<MNN::SequenceStatePolicy>();
        sequence.currentLength = 0;
        sequence.clearErases();
        sequence.setAppend(prefill);
        auto module = _makeAttentionModule(8, false, false, 1, meta);
        module->onForward({vector_to_var(pq), vector_to_var(prefillKey), vector_to_var(prefillValue), scalarMask()});
        sequence.sync();

        auto q1 = genProbeQuery(key, prefill);
        auto k1 = sliceRow(key, prefill);
        auto v1 = sliceRow(value, prefill);
        auto Q = vector_to_var(q1);
        auto K = vector_to_var(k1);
        auto V = vector_to_var(v1);
        auto mask = scalarMask();
        std::vector<std::vector<int>> noMask;
        for (int s = 0; s < steps; ++s) {
            const int row = prefill + s;
            q1 = genProbeQuery(key, row);
            k1 = sliceRow(key, row);
            v1 = sliceRow(value, row);
            expected_result = ref->onExecute(q1, k1, v1, noMask, 1);
            writeTensor3(Q, q1);
            writeTensor3(K, k1);
            writeTensor3(V, v1);
            sequence.setAppend(1);
            Output = nullptr;
            Output = module->onForward({Q, K, V, mask})[0];
            sequence.sync();
            if (!compareResult(1)) {
                MNN_PRINT("Error: %s failed at decode step %d (kvLen=%d)\n", tag, s, row + 1);
                return false;
            }
        }
        return true;
    }

public:
    AttentionKvBlockBoundaryTest() = default;
    virtual ~AttentionKvBlockBoundaryTest() = default;

    virtual bool run(int precision) {
        if (MNNTestSuite::get()->pStaus.forwardType == MNN_FORWARD_METAL) {
            ShapeGuard guard;
            NumHead = 2;
            KvNumHead = 1;
            HeadDim = 64;
            return runMetalSplitKvReplay(2040, 20, "split-KV replay crossing 2048") &&
                   runMetalSplitKvReplay(2550, 20, "split-KV replay partial growth");
        }
        // The remaining block/chunk tiering under test is CPU-only.
        if (MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_CPU) {
            return true;
        }
        ShapeGuard guard;
        // Qwen3-0.6B decode shape: GQA group = 2, 8 kv heads -> numUnits = 8.
        NumHead = 16;
        KvNumHead = 8;
        HeadDim = 128;

        // Single thread: physical V chunk 2048, logical block ALIMIN(2048, kvLen).
        if (!runAgainstReference(8, 1, 250, 10, "t1 short kv"))
            return false;
        if (!runAgainstReference(8, 1, 2040, 12, "t1 kv crossing 2048"))
            return false;
        // Prefill past the physical chunk boundary: the chunk gate has no insertLen term while the
        // logical-block gate does, so this prefills with 64-row blocks into 2048-row chunks and the
        // following decode must still read both chunks correctly.
        if (!runAgainstReference(8, 1, 2100, 10, "t1 prefill crossing chunk"))
            return false;

        // Multi thread: physical V chunk 64, logical block ALIMIN(256, kvLen) + sub-chunk addTile.
        if (!runAgainstReference(8, 4, 60, 10, "t4 kv crossing 64")) return false;
        if (!runAgainstReference(8, 4, 250, 12, "t4 kv crossing 256")) return false;
        if (!runAgainstReference(8, 4, 512, 16, "t4 pg512 decode past 512")) return false;
        if (!runAgainstReference(8, 4, 2040, 12, "t4 wide kv")) return false;
        HeadDim = 48;
        if (!runAgainstReference(8, 4, 60, 10, "t4 half-width tile fallback")) return false;
        HeadDim = 96;
        if (!runAgainstReference(8, 4, 60, 10, "t4 three wide tiles")) return false;
        HeadDim = 128;

        // A matching query should still select its key after TurboQuant compression.
        // Keep V unquantized and the history short to isolate the QK scale.
        if (!runAgainstReference(11, 1, 2, 1, "TQ3 key scale") ||
            !runAgainstReference(13, 1, 2, 1, "TQ4 key scale")) {
            return false;
        }

        // K-int8 KV cache: wide block is gated separately, use the flash on/off differential.
        if (!runFlashOnOffDiff(1, 1, 2040, 10, "quantK t1 kv crossing 2048"))
            return false;
        if (!runFlashOnOffDiff(1, 4, 250, 10, "quantK t4 kv crossing 256"))
            return false;

        NumHead = 8; HeadDim = 70;
        if (!runAgainstReference(8, 4, 250, 12, "t4 single query head tail")) return false;

        // kvSplit > 1 needs few kv heads: numUnits = 2 gives kvSplit = 2 at 2 threads.
        NumHead = 8;
        KvNumHead = 2;
        HeadDim = 128;
        if (!runAgainstReference(8, 4, 2040, 10, "t4 kvSplit merge wide kv"))
            return false;
        return true;
    }
};
MNNTestSuiteRegister(AttentionKvBlockBoundaryTest, "op/attention_kvblock");

class AttentionC4Test : public AttentionTest {
public:
    AttentionC4Test() = default;
    virtual ~AttentionC4Test() = default;

    bool compareC4Result(int seqLen, const char* caseName, float tolAbs = 0.0f, float tolRel = 0.0f) {
        auto outputInfo = Output->getInfo();
        if (outputInfo == nullptr) {
            MNN_ERROR("AttentionC4Test failed to get output info\n");
            return false;
        }
        auto logicalOutput = _Convert(Output, NCHW);
        const float* resultPtr = logicalOutput->readMap<float>();
        if (resultPtr == nullptr) {
            MNN_ERROR("AttentionC4Test failed to map output, expected seqLen=%d, output size=%zu\n", seqLen,
                      outputInfo->size);
            return false;
        }
        if (expected_result.size() != seqLen) {
            MNN_ERROR("AttentionC4Test expected result size mismatch: expected=%d, actual=%zu\n", seqLen,
                      expected_result.size());
            return false;
        }
        const int hidden = NumHead * HeadDim;
        std::vector<float> actual(seqLen * hidden);
        std::vector<float> expected(seqLen * hidden);
        for (int i = 0; i < seqLen; ++i) {
            for (int h = 0; h < NumHead; ++h) {
                for (int d = 0; d < HeadDim; ++d) {
                    int c = h * HeadDim + d;
                    int logicalIndex = i * hidden + c;
                    if (!std::isfinite(resultPtr[logicalIndex])) return false;
                    actual[logicalIndex] = resultPtr[logicalIndex];
                    expected[logicalIndex] = expected_result[i][h][d];
                }
            }
        }
        if (tolAbs > 0.0f || tolRel > 0.0f) {
            float maxError = 0.0f;
            for (size_t i = 0; i < actual.size(); ++i) {
                const float error = fabsf(actual[i] - expected[i]);
                const float allowed = tolAbs + tolRel * fabsf(expected[i]);
                if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) || error > allowed) {
                    MNN_ERROR("AttentionC4Test %s seq=%d index=%zu got=%.9g expected=%.9g error=%.9g limit=%.9g\n",
                              caseName, seqLen, i, actual[i], expected[i], error, allowed);
                    return false;
                }
                maxError = std::max(maxError, error);
            }
            MNN_PRINT("PASS C4 %s seq=%d max_abs_error=%.9g\n", caseName, seqLen, maxError);
            return true;
        }
        if (!checkVectorByRelativeError<float>(actual.data(), expected.data(), actual.size(), 0.02f)) {
            MNN_ERROR("AttentionC4Test failed for %s\n", caseName);
            return false;
        }
        return true;
    }

    bool runOne(int seqLen, int precision, float largeValue = 0.0f) {
        std::shared_ptr<NaiveAttention> naiveAttention(new NaiveAttention);
        generateInput(seqLen, precision);
        if (largeValue > 0.0f) {
            value[0][0][0] = largeValue;
            Value = vector_to_var(value);
        }
        generateMask(seqLen, seqLen);
        expected_result = naiveAttention->onExecute(query, key, value, mask, seqLen);

        auto decodeQuery = generateRandTensor(1, NumHead, HeadDim, precision);
        auto decodeKey = generateRandTensor(1, KvNumHead, HeadDim, precision);
        auto decodeValue = generateRandTensor(1, KvNumHead, HeadDim, precision);
        auto decodeQueryVar = vector_to_var(decodeQuery);
        auto decodeKeyVar = vector_to_var(decodeKey);
        auto decodeValueVar = vector_to_var(decodeValue);
        std::vector<std::vector<int>> decodeMask;

        attentionSequence().currentLength = 0;
        attentionSequence().clearErases();
        attentionSequence().setAppend(seqLen);
        auto attn = _makeAttentionModule(8, true, true);
        Output = attn->onForward({Query, Key, Value, Mask})[0];
        if (!compareC4Result(seqLen, "NCHW Q/K/V prefill")) {
            return false;
        }
        attentionSequence().sync();
        expected_result = naiveAttention->onExecute(decodeQuery, decodeKey, decodeValue, decodeMask, 1);
        attentionSequence().setAppend(1);
        Output = attn->onForward({decodeQueryVar, decodeKeyVar, decodeValueVar, Mask})[0];
        if (!compareC4Result(1, "NCHW Q/K/V decode")) {
            return false;
        }
        attentionSequence().sync();

        std::shared_ptr<NaiveAttention> naiveAttentionValueC4(new NaiveAttention);
        expected_result = naiveAttentionValueC4->onExecute(query, key, value, mask, seqLen);
        auto valueC4 = vector_to_c4_value(value);
        attentionSequence().currentLength = 0;
        attentionSequence().clearErases();
        attentionSequence().setAppend(seqLen);
        auto attnValueC4 = _makeAttentionModule(8, true, true);
        Output = attnValueC4->onForward({Query, Key, valueC4, Mask})[0];
        if (!compareC4Result(seqLen, "NCHW Q/K and C4 V prefill")) {
            return false;
        }
        attentionSequence().sync();

        if (seqLen == 32 && MNNTestSuite::get()->pStaus.forwardType == MNN_FORWARD_CPU) {
            // The first 29 causal outputs must not depend on the three padding rows.
            const int valid = 29;
            attentionSequence().currentLength = 0;
            attentionSequence().setAppend(valid);
            auto padded = _makeAttentionModule(8, true, true);
            Output = padded->onForward({Query, Key, valueC4, Mask})[0];
            expected_result.resize(valid);
            if (!compareC4Result(valid, "padded C4 value and output")) {
                return false;
            }
            attentionSequence().sync();
            attentionSequence().currentLength = seqLen;
        }

        auto decodeValueC4 = vector_to_c4_value(decodeValue);
        expected_result = naiveAttentionValueC4->onExecute(decodeQuery, decodeKey, decodeValue, decodeMask, 1);
        attentionSequence().setAppend(1);
        Output = attnValueC4->onForward({decodeQueryVar, decodeKeyVar, decodeValueC4, Mask})[0];
        if (!compareC4Result(1, "NCHW Q/K and C4 V decode")) {
            return false;
        }
        attentionSequence().sync();

        return true;
    }

    bool runTail(int seqLen, int precision) {
        generateInput(seqLen, precision);
        generateMask(seqLen, seqLen);
        auto valueC4 = vector_to_c4_value(value);

        std::shared_ptr<NaiveAttention> outputTailNaive(new NaiveAttention);
        expected_result = outputTailNaive->onExecute(query, key, value, mask, seqLen);
        attentionSequence().currentLength = 0;
        attentionSequence().clearErases();
        attentionSequence().setAppend(seqLen);
        auto outputTailAttn = _makeAttentionModule(8, true, true);
        Output = outputTailAttn->onForward({Query, Key, Value, Mask})[0];
        if (!compareC4Result(seqLen, "NCHW Q/K/V with C4 tail output")) {
            return false;
        }
        attentionSequence().sync();

        std::shared_ptr<NaiveAttention> valueTailNaive(new NaiveAttention);
        expected_result = valueTailNaive->onExecute(query, key, value, mask, seqLen);
        attentionSequence().currentLength = 0;
        attentionSequence().clearErases();
        attentionSequence().setAppend(seqLen);
        auto valueTailAttn = _makeAttentionModule(8, true, true);
        Output = valueTailAttn->onForward({Query, Key, valueC4, Mask})[0];
        if (!compareC4Result(seqLen, "NCHW Q/K with C4 tail V/output")) {
            return false;
        }
        attentionSequence().sync();

        return true;
    }

    virtual bool run(int precision) {
        OpenCLBufferScope clBufferScope;
        srand(2024);
        // Cross the fused prefill threshold with an odd row count, then append one decode token.
        return runOne(10, precision) && runOne(32, precision) &&
               (MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_METAL || runOne(129, precision));
    }
};

class AttentionC4TailTest : public AttentionC4Test {
public:
    virtual bool run(int precision) {
        OpenCLBufferScope clBufferScope;
        const int originalNumHead = NumHead;
        const int originalKvNumHead = KvNumHead;
        const int originalHeadDim = HeadDim;
        NumHead = 3;
        KvNumHead = 1;
        HeadDim = 4;
        srand(2024);
        bool tailPass = runTail(10, precision);
        NumHead = 2;
        tailPass = tailPass && runTail(10, precision);
        NumHead = originalNumHead;
        KvNumHead = originalKvNumHead;
        HeadDim = originalHeadDim;
        return tailPass;
    }
};

// head_dim 256 causal prefill, at Qwen3.5's full-attention shape (8 q heads,
// 2 kv heads, group 4). generateMask() emits the scalar sentinel that signals a
// kv-cache causal prefill, which is what selects the fused prefill kernels, so
// this is the correctness gate for the 8-output-tile tc path. 100 is a multiple
// of neither the 64-wide q tile nor the 32-wide kv tile.
class AttentionHeadDim256Test : public AttentionC4Test {
public:
    virtual bool run(int precision) {
        OpenCLBufferScope clBufferScope;
        const int originalNumHead = NumHead;
        const int originalKvNumHead = KvNumHead;
        const int originalHeadDim = HeadDim;
        NumHead = 8;
        KvNumHead = 2;
        HeadDim = 256;
        srand(2024);
        bool pass = true;
        for (int seq_len : {64, 100}) {
            std::shared_ptr<NaiveAttention> naiveAttention(new NaiveAttention);
            generateInput(seq_len, precision);
            generateMask(seq_len, seq_len);
            expected_result = naiveAttention->onExecute(query, key, value, mask, seq_len);
            for (bool outputC4 : {false, true}) {
                auto attn = _makeAttentionModule(8, outputC4, true);
                attentionSequence().currentLength = 0;
                attentionSequence().setAppend(seq_len);
                auto output = attn->onForward({Query, Key, Value, Mask})[0];
                Output = outputC4 ? _Convert(output, NCHW) : output;
                attentionSequence().sync();
                if (!compareResult(seq_len)) {
                    printf("Error: head_dim 256 causal prefill (seq_len=%d, outputC4=%d) unit test failed!\n",
                           seq_len, outputC4);
                    pass = false;
                    break;
                }
            }
            if (!pass) {
                break;
            }
        }
        if (pass && MNNTestSuite::get()->pStaus.forwardType == MNN_FORWARD_CPU) {
            // The K3 matrix path writes packed C4 output and carries the KV cache into decode.
            // Keep the portable stress value representable in native FP16 KV storage.
#ifdef MNN_USE_RVV
            constexpr float largeValue = 131072.0f; // RVV stores FP32 KV and narrows only inside the fast path.
#else
            constexpr float largeValue = 32768.0f;
#endif
            pass = runOne(192, precision) && runOne(64, precision, largeValue);
        }
        NumHead = originalNumHead;
        KvNumHead = originalKvNumHead;
        HeadDim = originalHeadDim;
        return pass;
    }
};

// The Metal fused prefill kernels (prefill_flash_attn_sg / prefill_flash_attn_tc)
// engage at seq>=1024 with the scalar causal sentinel. head_dim 64 and 128
// select different kv tile widths (32 / 16) and 1090 exercises the q-tile tail.
// head_dim 256 stays on the three-stage path, covering the q-sequence split that
// bounds its scratch.
class AttentionCausalPrefillTest : public AttentionTest {
public:
    virtual bool run(int precision) {
        const int originalNumHead = NumHead;
        const int originalKvNumHead = KvNumHead;
        const int originalHeadDim = HeadDim;
        NumHead = 2;
        KvNumHead = 1;
        srand(2024);
        bool pass = true;
        for (int head_dim : {64, 128, 256}) {
            HeadDim = head_dim;
            for (int seq_len : {1024, 1090}) {
                std::shared_ptr<NaiveAttention> naiveAttention(new NaiveAttention);
                generateInput(seq_len, precision);
                generateMask(seq_len, seq_len);
                expected_result = naiveAttention->onExecute(query, key, value, mask, seq_len);
                auto attn = _makeAttentionModule();
                attentionSequence().currentLength = 0;
                attentionSequence().setAppend(seq_len);
                Output = attn->onForward({Query, Key, Value, Mask})[0];
                attentionSequence().sync();
                if (!compareResult(seq_len)) {
                    printf("Error: causal prefill (head_dim=%d, seq_len=%d) unit test failed!\n", head_dim, seq_len);
                    pass = false;
                    break;
                }
            }
            if (!pass) {
                break;
            }
        }
        NumHead = originalNumHead;
        KvNumHead = originalKvNumHead;
        HeadDim = originalHeadDim;
        return pass;
    }
};

MNNTestSuiteRegister(AttentionC4Test, "op/attention_c4");
MNNTestSuiteRegister(AttentionC4TailTest, "op/attention_c4_tail");
MNNTestSuiteRegister(AttentionHeadDim256Test, "op/attention_hd256");
MNNTestSuiteRegister(AttentionCausalPrefillTest, "op/attention_prefill");

// ============================================================================
// Metal decode-path shape sweep + prefill-path coverage.
//
// Motivation: the Metal single-pass decode (decode_splitkv) auto-selects its
// simdgroups-per-threadgroup count as NSG = clamp(product / tgCount, 4, 32),
// where tgCount = batch * numHead / qhPerTg and product is the device bandwidth
// tier (256 / 512). For most head counts that is NOT a power of two, and the
// kernel's transposed cross-simdgroup reduce (MetalAttentionShader.hpp) only
// publishes output components owned by lanes sgitg + rep*NSG with
// rep < 32/NSG (integer division): e.g. NSG=12 covers lanes 0..23, so with
// DPT=4 the output dims 96..127 are never written -- stale garbage for ANY
// input data. MR 30076167 rounds NSG down to a power of two. The cases below
// sweep head counts whose auto NSG is non-pow2 on both bandwidth tiers and
// must therefore FAIL on the unfixed kernel and pass after the fix, while the
// pow2 controls (16/32/64 heads, narrow-cap shapes) pass on both.
//
// Input sensitivity: the shared generateRandTensor pattern makes every logit
// nearly equal, so softmax degenerates into a mean and one mis-addressed or
// unwritten slice moves the output by only ~1/kv. K rows here are +-1 sign
// vectors from a deterministic hash and each decode query is an exact copy of
// one K row: QK peaks at HeadDim/sqrt(HeadDim) ~ 11.3 against ~+-1 elsewhere,
// so the output is ~93% of that single V row and the unwritten tail is an
// O(1) error.
// ============================================================================

// [batch, len, heads, dim] built from a single-batch tensor, every batch
// receiving identical rows: each batch's KV cache then holds the same
// content, so the single-batch NaiveAttention reference applies to all.
static VARP _rowsToVar(const std::vector<std::vector<std::vector<float>>>& a, int batch, VARP var = nullptr) {
    const int len = (int)a.size();
    const int heads = (int)a[0].size();
    const int dim = (int)a[0][0].size();
    if (var == nullptr) {
        var = _Input({batch, len, heads, dim}, NCHW, halide_type_of<float>());
    }
    float* ptr = var->writeMap<float>();
    for (int b = 0; b < batch; ++b) {
        for (int i = 0; i < len; ++i) {
            for (int h = 0; h < heads; ++h) {
                ::memcpy(ptr + ((b * len + i) * heads + h) * dim, a[i][h].data(), dim * sizeof(float));
            }
        }
    }
    var->unMap();
    return var;
}

static VARP _scalarMask() {
    auto m = _Input({}, NCHW, halide_type_of<float>());
    m->writeMap<float>()[0] = 0.0f;
    return m;
}

// Static KV quantization via AttentionParam.mhq_quant (4 scales:
// q, k, qk, v). kScale/vScale != 0 turns on int8 KV storage.
static std::shared_ptr<Module> _makeAttentionModuleQuant(int attentionMode, bool outputC4, float qScale,
                                                         float kScale, float qkScale, float vScale) {
    auto Q = _Input();
    auto K = _Input();
    auto V = _Input();
    auto mask = _Input();
    std::shared_ptr<MNN::OpT> attention(new MNN::OpT);
    attention->type = MNN::OpType_Attention;
    attention->main.type = MNN::OpParameter_AttentionParam;
    attention->main.value = new MNN::AttentionParamT;
    attention->main.AsAttentionParam()->kv_cache = true;
    attention->main.AsAttentionParam()->output_c4 = outputC4;
    const float scales[4] = {qScale, kScale, qkScale, vScale};
    for (int i = 0; i < 4; ++i) {
        attention->main.AsAttentionParam()->mhq_quant.emplace_back(new MNN::TensorQuantInfoT);
        attention->main.AsAttentionParam()->mhq_quant.back()->scale = scales[i];
    }
    auto o = Variable::create(Expr::create(attention.get(), {Q, K, V, mask}));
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
    auto context = attentionContext();
    rtmgr->setHint(MNN::Interpreter::ATTENTION_OPTION, attentionMode);
    std::shared_ptr<Module> m(rtmgr->getInside()->loadModule({}, {}, {(uint8_t*)buffer.data(), buffer.size()}, rtmgr, nullptr, context));
    return m;
}

class AttentionDecodeTest : public AttentionTest {
protected:
    struct ShapeGuard {
        int n, kv, d;
        ShapeGuard() : n(NumHead), kv(KvNumHead), d(HeadDim) {}
        ~ShapeGuard() { NumHead = n; KvNumHead = kv; HeadDim = d; }
    };
    typedef std::vector<std::vector<std::vector<float>>> Tensor3;

    static Tensor3 genKeyRows(int len) {
        Tensor3 k(len);
        for (int j = 0; j < len; ++j) {
            k[j].resize(KvNumHead);
            for (int h = 0; h < KvNumHead; ++h) {
                k[j][h].resize(HeadDim);
                for (int d = 0; d < HeadDim; ++d) {
                    k[j][h][d] = (_kvbHash(j, h, d) & 1u) ? 1.0f : -1.0f;
                }
            }
        }
        return k;
    }
    static Tensor3 genValueRows(int len) {
        Tensor3 v(len);
        for (int j = 0; j < len; ++j) {
            v[j].resize(KvNumHead);
            for (int h = 0; h < KvNumHead; ++h) {
                v[j][h].resize(HeadDim);
                for (int d = 0; d < HeadDim; ++d) {
                    v[j][h][d] = (float)(_kvbHash(j + 7919u, h + 31u, d) % 2001u) / 1000.0f - 1.0f;
                }
            }
        }
        return v;
    }
    // Small-amplitude queries for the prefill segment; its output is never
    // checked, only the resulting KV cache contents matter.
    static Tensor3 genPrefillQuery(int len) {
        Tensor3 q(len);
        for (int i = 0; i < len; ++i) {
            q[i].resize(NumHead);
            for (int h = 0; h < NumHead; ++h) {
                q[i][h].resize(HeadDim);
                for (int d = 0; d < HeadDim; ++d) {
                    q[i][h][d] = (float)(_kvbHash(i + 104729u, h, d) % 101u) * 0.002f - 0.1f;
                }
            }
        }
        return q;
    }
    // Decode query that peaks on kv row `target`.
    static Tensor3 genProbeQuery(const Tensor3& key, int target) {
        const int group = NumHead / KvNumHead;
        Tensor3 q(1);
        q[0].resize(NumHead);
        for (int h = 0; h < NumHead; ++h) {
            q[0][h] = key[target][h / group];
        }
        return q;
    }
    static Tensor3 sliceRow(const Tensor3& src, int row) {
        Tensor3 out(1);
        out[0] = src[row];
        return out;
    }
    static Tensor3 sliceHead(const Tensor3& src, int len) {
        return Tensor3(src.begin(), src.begin() + len);
    }
    // Probe positions spread across the head dim and typical tile boundaries;
    // kvLen caps them for short cases.
    static int probeTarget(int step, int kvLen) {
        static const int kProbes[] = {0, 1, 30, 31, 63, 7, 15, 23, 47, 55, 2, 29, 40, 48, 56, 62};
        const int n = (int)(sizeof(kProbes) / sizeof(kProbes[0]));
        int t = kProbes[step % n];
        if (t >= kvLen) {
            t = kvLen - 1;
        }
        return t;
    }

    bool compareDecodeBatch(int batch, float tolAbs, float tolRel) {
        VARP logical = Output;
        if (mOutputC4) {
            logical = _Convert(Output, NCHW);
        }
        const float* resultPtr = logical->readMap<float>();
        if (nullptr == resultPtr) {
            MNN_ERROR("AttentionDecodeTest failed to map output\n");
            return false;
        }
        for (int b = 0; b < batch; ++b) {
            for (int h = 0; h < NumHead; ++h) {
                for (int d = 0; d < HeadDim; ++d) {
                    const int idx = (b * NumHead + h) * HeadDim + d;
                    const float got = resultPtr[idx];
                    const float exp = expected_result[0][h][d];
                    if (got != got) {
                        MNN_PRINT("AttentionDecodeTest: NaN at batch=%d head=%d dim=%d\n", b, h, d);
                        return false;
                    }
                    const float diff = fabsf(got - exp);
                    if (diff > tolAbs && diff > tolRel * fabsf(exp)) {
                        MNN_PRINT("AttentionDecodeTest: mismatch at batch=%d head=%d dim=%d: got=%f exp=%f\n",
                                  b, h, d, got, exp);
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // quantMode: 0 float, 9 dynamic int8 K, 10 dynamic int8 K+V, 11 static int8 K+V.
    // maskMode: 0 scalar causal sentinel, 1 trivial [1,1,1,1] ADD mask,
    //           2 materialized [1,1,1,kv] ADD mask plane.
    bool runDecodeCase(int numHead, int kvNumHead, int headDim, int batch, int prefill, int steps, int quantMode,
                       bool outputC4, int maskMode, bool chunked, const char* tag, bool reuseInputs = false) {
        NumHead = numHead;
        KvNumHead = kvNumHead;
        HeadDim = headDim;
        mOutputC4 = outputC4;
        const int total = prefill + steps;
        auto key = genKeyRows(total);
        auto value = genValueRows(total);
        auto pq = genPrefillQuery(prefill);
        auto prefillKey = sliceHead(key, prefill);
        auto prefillValue = sliceHead(value, prefill);

        std::shared_ptr<NaiveAttention> ref(new NaiveAttention);
        ref->appendHistory(prefillKey, prefillValue, prefill);

        std::shared_ptr<Module> module;
        if (quantMode == 11) {
            // Static scales: k/v = 1/127 reconstructs +-1 K exactly and keeps
            // V in [-1,1] within half an int8 step; q/qk scales are unused by
            // the Metal kernels, set to identity.
            module = _makeAttentionModuleQuant(8, outputC4, 1.0f, 1.0f / 127.0f, 1.0f, 1.0f / 127.0f);
        } else {
            module = _makeAttentionModule(quantMode, outputC4, false, -1, attentionContext(), std::string(), reuseInputs);
        }
        attentionSequence().currentLength = 0;
        attentionSequence().clearErases();
        if (chunked) {
            // Two prefills of prefill/2 each, exercising a second onResize on
            // top of a non-empty KV cache (the llm prompt-splitting pattern).
            // No GPU sync between them on purpose. That makes this the regression
            // test for a cross-command-buffer hazard: the second prefill's encode
            // runs on the CPU while the first prefill's command buffer is still
            // executing, so any uniform the encoder overwrites in place can be
            // picked up mid-flight by the first prefill's kernels. It used to fail
            // ~25-40% of the time here (KV row 0 never written, probe query reads
            // zeros, decode output ~21% off) because the KV-copy uniforms lived in
            // a persistent MTLBuffer; they are a setBytes argument now. Note the
            // hazard is NOT the KV-growth memcpy this case was originally written
            // for -- with prefill=64 the cache expands once, at the first prefill,
            // with nothing to copy, so expandKVCacheInMem's CPU memcpy never races
            // anything here. attentionSequence().sync() already rolls add into previous, so the
            // second prefill must not touch previous.
            const int half = prefill / 2;
            attentionSequence().setAppend(half);
            module->onForward({_rowsToVar(sliceHead(pq, half), batch), _rowsToVar(sliceHead(prefillKey, half), batch),
                               _rowsToVar(sliceHead(prefillValue, half), batch), _scalarMask()});
            attentionSequence().sync();
            Tensor3 prefillKeyTail(prefillKey.begin() + half, prefillKey.end());
            Tensor3 prefillValueTail(prefillValue.begin() + half, prefillValue.end());
            attentionSequence().setAppend(prefill - half);
            module->onForward({_rowsToVar(sliceHead(pq, half), batch), _rowsToVar(prefillKeyTail, batch),
                               _rowsToVar(prefillValueTail, batch), _scalarMask()});
            attentionSequence().sync();
        } else if (prefill > 0) {
            attentionSequence().setAppend(prefill);
            module->onForward({_rowsToVar(pq, batch), _rowsToVar(prefillKey, batch),
                               _rowsToVar(prefillValue, batch), _scalarMask()});
            attentionSequence().sync();
        }

        std::vector<std::vector<int>> noMask;
        const float tolAbs = (quantMode != 0) ? 0.03f : 0.005f;
        const float tolRel = (quantMode != 0) ? 0.12f : 0.05f;
        VARP queryVar, keyVar, valueVar;
        VARP causalMask = reuseInputs ? _scalarMask() : nullptr;
        for (int s = 0; s < steps; ++s) {
            const int kvLen = prefill + s + 1;
            auto q1 = genProbeQuery(key, probeTarget(s, kvLen));
            auto k1 = sliceRow(key, prefill + s);
            auto v1 = sliceRow(value, prefill + s);
            expected_result = ref->onExecute(q1, k1, v1, noMask, 1);
            attentionSequence().setAppend(1);
            VARP maskVar;
            if (maskMode == 1) {
                // Non-scalar but single-element all-zero ADD mask: the
                // trivialFloatMask branch of the decode dispatch.
                maskVar = _Input({1, 1, 1, 1}, NCHW, halide_type_of<float>());
                maskVar->writeMap<float>()[0] = 0.0f;
            } else if (maskMode == 2) {
                // Real mask plane over the whole kv axis: neither causal nor
                // trivial, so decode falls back to the three-stage path.
                maskVar = _Input({1, 1, 1, kvLen}, NCHW, halide_type_of<float>());
                ::memset(maskVar->writeMap<float>(), 0, kvLen * sizeof(float));
            } else {
                maskVar = reuseInputs ? causalMask : _scalarMask();
            }
            queryVar = _rowsToVar(q1, batch, reuseInputs ? queryVar : nullptr);
            keyVar = _rowsToVar(k1, batch, reuseInputs ? keyVar : nullptr);
            valueVar = _rowsToVar(v1, batch, reuseInputs ? valueVar : nullptr);
            Output = module->onForward({queryVar, keyVar, valueVar, maskVar})[0];
            attentionSequence().sync();
            if (!compareDecodeBatch(batch, tolAbs, tolRel)) {
                MNN_PRINT("Error: %s failed at decode step %d (kvLen=%d, probe=%d)\n", tag, s, kvLen,
                          probeTarget(s, kvLen));
                return false;
            }
        }
        return true;
    }

public:
    AttentionDecodeTest() = default;
    virtual ~AttentionDecodeTest() = default;

    virtual bool run(int precision) {
        ShapeGuard guard;
        srand(2024);
        bool pass = true;
        // Fused single-pass decode sweep at group=2, hd=128, batch=1.
        // Auto NSG on the 256-product tier / 512-product tier:
        // One pow2 control per bandwidth tier plus the non-pow2 shapes:
        //   16q->16/32 (control)   20q->12/25 (bug)   24q->10/21 (bug)   64q->8/16 (control)
        for (int numHead : {16, 20, 24, 64}) {
            pass &= runDecodeCase(numHead, numHead / 2, 128, 1, 64, 4, 0, false, 0, false,
                                  "decode nsg sweep");
        }
        // batch>1 is not covered: attention KV caches (CPU and Metal) are
        // allocated per-token without a batch dimension, so multi-batch runs
        // write past the cache and fail on both backends. The engine only
        // runs attention with batch=1.
        // The bug is kv-length independent: it must also fire right at the
        // single-pass threshold and past the narrow-cap cutoff.
        pass &= runDecodeCase(48, 24, 128, 1, 2, 4, 0, false, 0, false, "decode tiny kv");
        pass &= runDecodeCase(48, 24, 128, 1, 511, 4, 0, false, 0, false, "decode long kv");
        // Narrow-cap shapes (tgCount < 16): NSG capped at 16. prefill=510
        // crosses the totalKv<512 cap boundary mid-stream (NSG 16 -> 32).
        pass &= runDecodeCase(8, 4, 128, 1, 64, 4, 0, false, 0, false, "decode narrow cap");
        pass &= runDecodeCase(8, 4, 128, 1, 510, 6, 0, false, 0, false, "decode cap crossing");
        // GQA group 4 and 8 shapes (Qwen3.5-class).
        pass &= runDecodeCase(8, 2, 128, 1, 64, 4, 0, false, 0, false, "decode group4");
        pass &= runDecodeCase(16, 2, 128, 1, 64, 4, 0, false, 0, false, "decode group8");
        // MQA group=1 in the single-pass kernel.
        pass &= runDecodeCase(16, 16, 128, 1, 64, 4, 0, false, 0, false, "decode mqa");
        // kv==1 at the first step stays on the fused qk_softmax kernel
        // (single-pass needs totalKv >= 2); step 1 crosses over to splitkv.
        pass &= runDecodeCase(16, 8, 128, 1, 0, 4, 0, false, 0, false, "decode kv1 fused");
        // head_dim 64 / 256 (DPT 2 / 8) and 96 (hd%32 != 0 -> qk_softmax).
        pass &= runDecodeCase(16, 8, 64, 1, 64, 4, 0, false, 0, false, "decode hd64");
        pass &= runDecodeCase(16, 8, 256, 1, 64, 4, 0, false, 0, false, "decode hd256");
        pass &= runDecodeCase(16, 8, 96, 1, 64, 4, 0, false, 0, false, "decode hd96");
        // Mask variants: trivial single-element tensor mask (single-pass) and a
        // real [1,1,1,kv] plane (three-stage decode).
        pass &= runDecodeCase(16, 8, 128, 1, 64, 4, 0, false, 1, false, "decode trivial mask");
        pass &= runDecodeCase(16, 8, 128, 1, 64, 4, 0, false, 2, false, "decode plane mask");
        // C4 output (ATTENTION_C4 kernel variant).
        pass &= runDecodeCase(16, 8, 128, 1, 64, 4, 0, true, 0, false, "decode out c4");
        // Chunked double prefill, then decode.
        pass &= runDecodeCase(16, 8, 128, 1, 64, 4, 0, false, 0, true, "decode chunked");
        // KV quantization: dynamic int8 K / K+V and static mhq_quant scales.
        pass &= runDecodeCase(16, 8, 128, 1, 64, 4, 9, false, 0, false, "decode quant k");
        pass &= runDecodeCase(16, 8, 128, 1, 64, 4, 10, false, 0, false, "decode quant kv");
        pass &= runDecodeCase(16, 8, 128, 1, 64, 4, 11, false, 0, false, "decode static quant");
        // Fixed input shapes and buffers cross two Vulkan KV-cache growth boundaries.
        // Surrounding unary ops also check ordering across batch-recorded command segments.
        pass &= runDecodeCase(4, 2, 64, 1, 4, 140, 0, false, 0, false, "decode cache growth", true);
        return pass;
    }

private:
    bool mOutputC4 = false;
};

// Routing is data-driven (seq / head_dim / group / KV quant / device), so tags name shapes, not kernels.
class AttentionPrefillPathTest : public AttentionC4Test {
public:
    virtual bool run(int precision) {
        const int savedNumHead = NumHead;
        const int savedKvNumHead = KvNumHead;
        const int savedHeadDim = HeadDim;
        mPrecision = precision;
        srand(2024);
        bool pass = true;
        // Fused-prefill shapes (group 1/2/4/8, hd 64/128/256). batch>1 is not
        // covered: the KV cache is allocated per-token without a batch
        // dimension (MetalKVCache::onAlloc), so batch>1 prefill writes
        // past the cache buffer; the engine itself only runs batch=1.
        pass &= runPrefillCase(16, 8, 128, 1, 192, 8, false, 0.0f, 0.0f, "g2 hd128 seq192");
        pass &= runPrefillCase(16, 8, 128, 1, 511, 8, false, 0.0f, 0.0f, "g2 hd128 seq511");
        // Cross the 256-group query grid boundary with a partial final tile.
        if (MNNTestSuite::get()->pStaus.forwardType == MNN_FORWARD_METAL) {
            pass &= runPrefillCase(32, 8, 128, 1, 513, 8, false, 0.0f, 0.0f, "g4 hd128 seq513");
        }
        pass &= runPrefillCase(16, 4, 128, 1, 192, 8, false, 0.0f, 0.0f, "g4 hd128");
        pass &= runPrefillCase(32, 4, 128, 1, 192, 8, false, 0.0f, 0.0f, "g8 hd128");
        pass &= runPrefillCase(16, 16, 128, 1, 192, 8, false, 0.0f, 0.0f, "g1 mqa hd128");
        pass &= runPrefillCase(16, 8, 64, 1, 192, 8, false, 0.0f, 0.0f, "g2 hd64");
        pass &= runPrefillCase(8, 2, 256, 1, 192, 8, false, 0.0f, 0.0f, "g4 hd256");
        // hint=0: same routes on Metal, kept as a config-parsing control.
        pass &= runPrefillCase(16, 8, 128, 1, 192, 0, false, 0.0f, 0.0f, "hint0 seq192");
        pass &= runPrefillCase(16, 8, 128, 1, 511, 0, false, 0.0f, 0.0f, "hint0 seq511");
        // hd 96 is in no fused kernel's support set -> three-stage.
        pass &= runPrefillCase(16, 8, 96, 1, 192, 8, false, 0.0f, 0.0f, "prefill hd96");
        // C4 output on the fused prefill.
        pass &= runPrefillCase(16, 8, 128, 1, 192, 8, true, 0.0f, 0.0f, "fused out c4");
        pass &= runPrefillCase(16, 8, 128, 1, 256, 8, true, 0.0f, 0.0f, "fa out c4 seq256");
        pass &= runPrefillCase(16, 8, 128, 1, 512, 8, true, 0.0f, 0.0f, "fa out c4 seq512");
        pass &= runPrefillCase(16, 8, 128, 1, 513, 8, true, 0.0f, 0.0f, "fa out c4 seq513");
        // KV quantization on prefill (relaxed tolerance).
        pass &= runPrefillCase(16, 8, 128, 1, 192, 9, false, 0.03f, 0.12f, "prefill quant k");
        pass &= runPrefillCase(16, 8, 128, 1, 192, 10, false, 0.03f, 0.12f, "prefill quant kv");
        pass &= runPrefillCase(16, 8, 128, 1, 192, 11, false, 0.03f, 0.12f, "prefill static quant");

        NumHead = savedNumHead;
        KvNumHead = savedKvNumHead;
        HeadDim = savedHeadDim;
        return pass;
    }

protected:
    enum class PrefillInput { Periodic, Random, Focused, Subnormal, EvenHeadFallback, OddHeadFallback };

    void generatePrefillInput(int seq, PrefillInput pattern) {
        generateInput(seq, mPrecision);
        if (pattern == PrefillInput::Periodic) {
            return;
        }
        std::mt19937 random(20261130u);
        auto next = [&random]() { return (static_cast<int>(random() % 2001) - 1000) / 1000.0f; };
        for (int row = 0; row < seq; ++row) {
            for (int head = 0; head < KvNumHead; ++head) {
                for (int d = 0; d < HeadDim; ++d) {
                    key[row][head][d] = next();
                    value[row][head][d] = next();
                }
            }
            for (int head = 0; head < NumHead; ++head) {
                for (int d = 0; d < HeadDim; ++d) {
                    query[row][head][d] = next();
                }
            }
        }
        switch (pattern) {
            case PrefillInput::Focused:
                generateFocusedInput(seq);
                break;
            case PrefillInput::Subnormal:
                generateSubnormalInput(seq);
                break;
            case PrefillInput::EvenHeadFallback:
                generateMixedHeadInput(seq, 0, random);
                break;
            case PrefillInput::OddHeadFallback:
                generateMixedHeadInput(seq, 1, random);
                break;
            case PrefillInput::Periodic:
            case PrefillInput::Random:
                break;
        }
    }

    void generateFocusedInput(int seq) {
        // Exact FP16 keys make this case sensitive to indexing and causal-mask errors.
        for (auto& row : key) {
            for (auto& head : row) {
                for (auto& component : head) {
                    component = component >= 0.0f ? 1.0f : -1.0f;
                }
            }
        }
        for (int row = 0; row < seq; ++row) {
            for (int head = 0; head < NumHead; ++head) {
                const int target = row % 2 == 0 ? (row * 37 + head * 11) % (row + 1) : std::min(row + 1, seq - 1);
                for (int d = 0; d < HeadDim; ++d) {
                    query[row][head][d] = 6.0f * key[target][head / 2][d];
                }
            }
        }
    }

    void generateSubnormalInput(int seq) {
        const float inverseScale = sqrtf(static_cast<float>(HeadDim));
        for (int row = 0; row < seq; ++row) {
            for (int head = 0; head < KvNumHead; ++head) {
                for (int d = 0; d < HeadDim; ++d) {
                    const float sign = key[row][head][d] >= 0.0f ? 1.0f : -1.0f;
                    key[row][head][d] = sign * 2048.0f * (1 + d % 4);
                }
            }
            for (int head = 0; head < NumHead; ++head) {
                for (int d = 0; d < HeadDim; ++d) {
                    const float sign = query[row][head][d] >= 0.0f ? 1.0f : -1.0f;
                    query[row][head][d] = sign * std::ldexp(inverseScale, -20 + d % 4);
                }
            }
        }
    }

    void generateMixedHeadInput(int seq, int fallbackHead, std::mt19937& random) {
        const float inverseScale = sqrtf(static_cast<float>(HeadDim));
        for (int row = 0; row < seq; ++row) {
            for (int head = 0; head < KvNumHead; ++head) {
                for (int d = 0; d < HeadDim; ++d) {
                    key[row][head][d] = static_cast<float>(static_cast<int>(random() % 2049) - 1024) / 1024.0f;
                }
            }
            for (int head = 0; head < NumHead; ++head) {
                query[row][head][0] = std::ldexp(inverseScale, -20);
            }
            // A scaled Q containing 2^-24 and 64 cannot be shifted into FP16's normal range.
            for (int head = fallbackHead; head < NumHead; head += 2) {
                query[row][head][0] = std::ldexp(inverseScale, -24);
                query[row][head][1] = inverseScale * 64.0f;
            }
        }
    }

    // quantMode: 0 float, 9/10 dynamic quant, 11 static quant (see runDecodeCase).
    bool runPrefillCase(int numHead, int kvNumHead, int headDim, int batch, int seq, int quantMode, bool outputC4,
                        float tolAbs, float tolRel, const char* tag, PrefillInput pattern = PrefillInput::Periodic,
                        const decltype(expected_result)* prefixReference = nullptr) {
        NumHead = numHead;
        KvNumHead = kvNumHead;
        HeadDim = headDim;
        std::shared_ptr<NaiveAttention> naiveAttention(new NaiveAttention);
        generatePrefillInput(seq, pattern);
        if (quantMode == 11) {
            // Static scales put K/V in [-1,1] inside the int8 cache; full-range
            // data would saturate there while the unquantized reference stays
            // full-range. Regenerate K/V at small magnitude so quantization
            // stays exact (<= half an int8 step).
            key   = generateRandTensor(seq, KvNumHead, HeadDim, 2);
            value = generateRandTensor(seq, KvNumHead, HeadDim, 2);
        }
        generateMask(seq, seq);
        if (prefixReference != nullptr) {
            expected_result.assign(prefixReference->begin(), prefixReference->begin() + seq);
        } else {
            expected_result = naiveAttention->onExecute(query, key, value, mask, seq);
        }
        std::shared_ptr<Module> module;
        if (quantMode == 11) {
            module = _makeAttentionModuleQuant(8, outputC4, 1.0f, 1.0f / 127.0f, 1.0f, 1.0f / 127.0f);
        } else {
            module = _makeAttentionModule(quantMode, outputC4);
        }
        attentionSequence().currentLength = 0;
        attentionSequence().clearErases();
        attentionSequence().setAppend(seq);
        auto outputs = module->onForward({_rowsToVar(query, batch), _rowsToVar(key, batch), _rowsToVar(value, batch),
                                          _scalarMask()});
        if (outputs.empty() || !outputs[0].get()) {
            MNN_ERROR("Error: %s forward failed\n", tag);
            return false;
        }
        Output = outputs[0];
        attentionSequence().sync();
        if (outputC4) {
            if (!compareC4Result(seq, tag, tolAbs, tolRel)) {
                MNN_PRINT("Error: %s (seq=%d, %dq/%dkv/hd%d, batch=%d) unit test failed!\n", tag, seq,
                          numHead, kvNumHead, headDim, batch);
                return false;
            }
            return true;
        }
        const float* resultPtr = Output->readMap<float>();
        if (nullptr == resultPtr) {
            MNN_PRINT("Error: %s failed to map output\n", tag);
            return false;
        }
        for (int i = 0; i < seq; ++i) {
            for (int j = 0; j < NumHead; ++j) {
                for (int k = 0; k < HeadDim; ++k) {
                    const float got = resultPtr[(i * NumHead + j) * HeadDim + k];
                    const float exp = expected_result[i][j][k];
                    if (got != got) {
                        MNN_PRINT("Error: %s NaN at [%d][%d][%d]\n", tag, i, j, k);
                        Output->unMap();
                        return false;
                    }
                    const float diff = fabsf(got - exp);
                    if (diff > (tolAbs > 0.0f ? tolAbs : diff_threshold) &&
                        diff > (tolRel > 0.0f ? tolRel : diff_percent_threshold) * fabsf(exp)) {
                        MNN_PRINT("Error: %s (seq=%d, %dq/%dkv/hd%d, batch=%d) mismatch at [%d][%d][%d]: "
                                  "got=%f exp=%f\n",
                                  tag, seq, numHead, kvNumHead, headDim, batch, i, j, k, got, exp);
                        Output->unMap();
                        return false;
                    }
                }
            }
        }
        Output->unMap();
        return true;
    }

    int mPrecision = 2;
};

class AttentionC4PrefillTest : public AttentionPrefillPathTest {
public:
    bool run(int precision) override {
        MNNTEST_CPU_ONLY();
        const int savedNumHead = NumHead;
        const int savedKvNumHead = KvNumHead;
        const int savedHeadDim = HeadDim;
        mPrecision = precision;
        bool pass = true;
        const bool isFp16 = (precision == MNN::BackendConfig::Precision_Low);
        const bool isBf16 = (precision == MNN::BackendConfig::Precision_Low_BF16);
        const float tolAbs = isBf16 ? 5.0e-2f : (isFp16 ? 1.0e-2f : 5.0e-4f);
        const float tolRel = isBf16 ? 5.0e-2f : (isFp16 ? 2.0e-2f : 2.0e-3f);
        pass &= runPrefillCase(16, 8, 128, 1, 513, 8, true, tolAbs, tolRel, "fa out c4 random", PrefillInput::Random);
        const auto prefixReference = expected_result;
        // Causal outputs depend only on the visible prefix, so reuse the longest scalar reference.
        for (int seq : {64, 128, 192, 255, 256, 257, 320, 384, 448, 511, 512}) {
            pass &= runPrefillCase(16, 8, 128, 1, seq, 8, true, tolAbs, tolRel, "fa out c4 random",
                                   PrefillInput::Random, &prefixReference);
        }
        struct TestCase {
            PrefillInput input;
            const char* name;
        };
        const TestCase cases[] = {
            {PrefillInput::Focused, "fa out c4 focused"},
            {PrefillInput::Subnormal, "fa out c4 subnormal Q"},
            {PrefillInput::EvenHeadFallback, "fa out c4 even head fallback"},
            {PrefillInput::OddHeadFallback, "fa out c4 odd head fallback"},
        };
        for (const auto& testCase : cases) {
            if ((isFp16 || isBf16) &&
                (testCase.input == PrefillInput::EvenHeadFallback || testCase.input == PrefillInput::OddHeadFallback)) {
                // Mixed-head fallback constructs an FP32 Q spanning 2^-24..64 to verify FP32->FP16 dynamic-range fallback;
                // under low-precision backends Q is quantized to FP16/BF16 before attention runs.
                continue;
            }
            pass &= runPrefillCase(16, 8, 128, 1, 256, 8, true, tolAbs, tolRel, testCase.name, testCase.input);
        }
        NumHead = savedNumHead;
        KvNumHead = savedKvNumHead;
        HeadDim = savedHeadDim;
        return pass;
    }
};

MNNTestSuiteRegister(AttentionDecodeTest, "op/attention_decode");
MNNTestSuiteRegister(AttentionPrefillPathTest, "op/attention_prefill_paths");

#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
static std::shared_ptr<Executor> metalAttentionExecutor() {
    const auto status = MNNTestSuite::get()->pStaus;
    MNN::BackendConfig config;
    config.memory = (MNN::BackendConfig::MemoryMode)status.memory;
    config.precision = (MNN::BackendConfig::PrecisionMode)status.precision;
    config.power = (MNN::BackendConfig::PowerMode)status.power;
    return Executor::newExecutor(MNN_FORWARD_METAL, config, std::max(status.thread, 1));
}

class AttentionFp8PrefixSwitchTest : public AttentionPrefixCacheModeSwitchTest {
public:
    bool run(int precision) override {
        if (!MNN::MetalFp8::deviceSupported()) {
            ++MNNTestSuite::get()->skipped;
            return true;
        }
        ExecutorScope scope(metalAttentionExecutor());
        const float tolerance = precision == MNN::BackendConfig::Precision_High ? _opExprDiffThreshold(precision) : 0.1f;
        return MNNCreateDir(kAttentionPrefixCacheDir) && runMode(15, precision, tolerance, false) &&
               runMode(15, precision, tolerance, true);
    }
};
MNNTestSuiteRegister(AttentionFp8PrefixSwitchTest, "metal/fp8/prefix_switch");

// Reject unquantized KV/Q/P references to distinguish the native path from fallback.
class AttentionFp8Test : public MNNTestCase {
public:
    virtual bool run(int precision) override {
        auto suite = MNNTestSuite::get();
        if (MNN_FORWARD_METAL != (MNNForwardType)suite->pStaus.forwardType) {
            return true;
        }
        if (!MNN::MetalFp8::deviceSupported()) {
            ++suite->skipped;
            MNN_PRINT("\tskip: Metal FP8 attention needs the tensor-op build, SDK/OS 27+ and an Apple11+ GPU\n");
            return true;
        }
        ExecutorScope scope(metalAttentionExecutor());
        mPrecision = precision;
        mHalf = precision != (int)MNN::BackendConfig::Precision_High;
        MNN_PRINT("attention_fp8: option=15, no scales; eligible causal prefill expected_path=%s\n",
                  mFaTcEnabled ? "FA-TC(FP8-Q/KV/P)"
                               : (mHalf ? "fallback(FP16-Q/decoded-FP8-KV)"
                                        : "fallback(FP32-Q/decoded-FP8-KV)"));
        return runOne(2, 16, 4, 128, true, true, Causal, false, "S16 D128 B2 C4 V/output") &&
               runOne(1, 64, 4, 64, false, false, Causal, false, "S64 D64") &&
               runOne(1, 64, 4, 64, false, false, Causal, false, "S64 D64 KV1 unaligned stride", 1) &&
               runOne(1, 64, 6, 64, false, false, Causal, false, "S64 D64 KV3 unaligned stride", 3) &&
               runOne(2, 64, 4, 64, true, true, Causal, false, "S64 D64 B2 KV1 aligned stride", 1) &&
               runOne(2, 77, 4, 128, true, true, Causal, false, "S77 D128 B2 C4 V/output") &&
               runOne(2, 77, 8, 256, true, true, Causal, false, "S77 D256 B2 C4 V/output") &&
               runOne(1, 129, 8, 256, false, true, Causal, false, "S129 D256 GQA4 C4 output") &&
               runOne(1, 320, 4, 128, true, false, Causal, false, "S320 D128 C4 V") &&
               runOne(1, 512, 4, 64, false, true, Causal, false, "S512 D64 C4 output") &&
               runOne(1, 512, 4, 128, false, true, Causal, false, "S512 D128 C4 output") &&
               runOne(2, 7, 4, 64, true, true, Causal, true, "short prefill RNE/saturation") &&
               runOne(2, 77, 4, 128, false, false, Bidirectional, false, "bidirectional B2") &&
               runOne(2, 64, 4, 64, true, true, Dense, false, "dense mask B2 C4") &&
               runIncremental(4, 65) && runIncremental(2) && runIncremental(4) && runIncremental(8) &&
               runIncremental(4, 128) && runIncremental(8, 256) && runIncremental(4, 192) &&
               runIncremental(8, 128, 480) && runLongHistory(64) && runLongHistory(128);
    }

private:
    enum MaskMode { Causal, Bidirectional, Dense };
    enum Quantization { QuantKV = 1, QuantQ = 2, QuantP = 4 };
    struct Input {
        int length;
        std::vector<float> query, key, value;
    };
    struct Error {
        float maximum = 0.0f;
        double relativeL2 = 0.0;
        size_t rejected = 0;
        size_t worst = 0;
        bool finite = true;
    };

    static uint32_t _hash(uint32_t a, uint32_t b, uint32_t c) {
        uint32_t h = a * 2654435761u + b * 2246822519u + c * 3266489917u;
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        return h;
    }
    static float fp8(float value) { return MNN::MetalFp8::decode(MNN::MetalFp8::encode(value)); }
    static float half(float value) {
        uint32_t bits;
        ::memcpy(&bits, &value, sizeof(bits));
        const unsigned exponent = (bits >> 23) & 255;
        uint16_t result = (bits >> 16) & 0x8000;
        if (exponent == 255) {
            return value;
        }
        if (exponent > 142) {
            result |= 0x7c00;
        } else if (exponent >= 102) {
            const bool normal = exponent >= 113;
            const unsigned shift = normal ? 13 : 126 - exponent;
            const unsigned mantissa = (bits & 0x7fffff) | (normal ? 0 : 0x800000);
            unsigned rounded = mantissa >> shift;
            const unsigned remainder = mantissa & ((1u << shift) - 1);
            const unsigned midpoint = 1u << (shift - 1);
            rounded += remainder > midpoint || (remainder == midpoint && (rounded & 1));
            result |= (normal ? (exponent - 112) << 10 : 0) + rounded;
        }
        return MNN::MetalFp8::decodeFp16(result);
    }
    float physical(float value) const { return mHalf ? half(value) : value; }
    static float noise(int batch, int token, int head, int dim, int stream) {
        return (float)(_hash(token + batch * 1009u, head + stream * 131u, dim + stream * 7919u) % 2001u) /
                   1000.0f -
               1.0f;
    }
    static float keyValue(int batch, int token, int head, int dim) {
        return 1.6f * (1.0f + 0.1f * ((token / 32) % 4)) * noise(batch, token, head, dim, 1) + 0.03f * (token % 5) +
               0.07f * batch;
    }
    Input generate(int length, int firstToken, bool edges = false) const {
        Input input;
        input.length = length;
        input.query.resize(mBatch * length * mHeads * mDim);
        input.key.resize(mBatch * length * mKvHeads * mDim);
        input.value.resize(input.key.size());
        const float edgeValues[] = {500.0f,        -500.0f,        1.0625f,  1.1875f,  0.0009765625f,
                                    0.0029296875f, -0.0029296875f, 1.06251f, -1.18749f};
        for (int b = 0; b < mBatch; ++b) {
            for (int s = 0; s < length; ++s) {
                const int token = firstToken + s;
                for (int h = 0; h < mKvHeads; ++h) {
                    for (int d = 0; d < mDim; ++d) {
                        const int i = ((b * length + s) * mKvHeads + h) * mDim + d;
                        input.key[i] = keyValue(b, token, h, d);
                        input.value[i] = 2.4f * noise(b, token, h, d, 2) + 0.13f * ((token + 3 * h) % 7 - 3);
                        if (edges && d < (int)(sizeof(edgeValues) / sizeof(float))) {
                            input.value[i] = edgeValues[d] * ((b + token) % 2 ? -1.0f : 1.0f);
                        }
                    }
                }
                for (int h = 0; h < mHeads; ++h) {
                    int target = (17 * token + 11 * h + 3 * b) % (token + 1);
                    if (length == 1) {
                        const int probes[] = {0, std::min(31, token), token / 2, token};
                        target = probes[(token + h + b) % 4];
                    }
                    for (int d = 0; d < mDim; ++d) {
                        const int i = ((b * length + s) * mHeads + h) * mDim + d;
                        input.query[i] = (0.55f + 0.04f * (h % 4)) * keyValue(b, target, h / (mHeads / mKvHeads), d) +
                                         0.25f * noise(b, token, h, d, 3);
                    }
                }
            }
        }
        return input;
    }
    static VARP tensor(const std::vector<float>& data, const std::vector<int>& shape) {
        auto result = _Input(shape, NCHW, halide_type_of<float>());
        ::memcpy(result->writeMap<float>(), data.data(), data.size() * sizeof(float));
        result->unMap();
        return result;
    }
    VARP valueTensor(const Input& input) const {
        if (!mValueC4) {
            return tensor(input.value, {mBatch, input.length, mKvHeads, mDim});
        }
        return _Convert(tensor(input.value, {mBatch * input.length, mKvHeads * mDim, 1, 1}), NC4HW4);
    }
    static float maskBias(int batch, int query, int key) {
        return (3 * key + 7 * query + batch) % 11 < 3 ? kMaskNegative : 0.0f;
    }
    VARP maskTensor(int length, MaskMode mode) const {
        if (mode == Causal) {
            return _Scalar<float>(MNN::kAttentionMaskCausal);
        }
        if (mode == Bidirectional) {
            return tensor({MNN::kAttentionMaskBidirectional}, {1});
        }
        std::vector<float> bias(mBatch * length * mLength);
        for (int b = 0; b < mBatch; ++b) {
            for (int q = 0; q < length; ++q) {
                for (int k = 0; k < mLength; ++k) {
                    bias[(b * length + q) * mLength + k] = maskBias(b, q, k);
                }
            }
        }
        return tensor(bias, {mBatch, 1, length, mLength});
    }

    void reset(int batch, int heads, int dim, bool valueC4, bool outputC4) {
        mBatch = batch;
        mHeads = heads;
        mKvHeads = 2;
        mDim = dim;
        mValueC4 = valueC4;
        mOutputC4 = outputC4;
        mLength = 0;
        mPhysicalKey.clear();
        mPhysicalValue.clear();
        mKey.clear();
        mValue.clear();
    }
    void append(const Input& input) {
        for (int s = 0; s < input.length; ++s) {
            for (int b = 0; b < mBatch; ++b) {
                for (int h = 0; h < mKvHeads; ++h) {
                    for (int d = 0; d < mDim; ++d) {
                        const int i = ((b * input.length + s) * mKvHeads + h) * mDim + d;
                        const float k = physical(input.key[i]);
                        const float v = physical(input.value[i]);
                        mPhysicalKey.push_back(k);
                        mPhysicalValue.push_back(v);
                        mKey.push_back(fp8(k));
                        mValue.push_back(fp8(v));
                    }
                }
            }
        }
        mLength += input.length;
    }
    void compact(int remove, int keepTail) {
        const int stride = mBatch * mKvHeads * mDim;
        const int prefix = (mLength - remove) * stride;
        const int tail = (mLength - keepTail) * stride;
        for (auto data : {&mPhysicalKey, &mPhysicalValue, &mKey, &mValue}) {
            std::copy(data->begin() + tail, data->end(), data->begin() + prefix);
            data->resize(prefix + keepTail * stride);
        }
        mLength -= remove - keepTail;
    }

    std::vector<float> reference(const Input& input, MaskMode mask, bool faTc, unsigned quantization,
                                 bool halfP = false) const {
        const auto& key = quantization & QuantKV ? mKey : mPhysicalKey;
        const auto& value = quantization & QuantKV ? mValue : mPhysicalValue;
        const int past = mLength - input.length;
        const float scale = 1.0f / sqrtf((float)mDim);
        const float scaleLog2 = scale * 1.4426950408889634f;
        std::vector<float> output(input.query.size());
        std::vector<float> query(mDim), scores(mLength), numerator(mDim);
        for (int b = 0; b < mBatch; ++b) {
            for (int q = 0; q < input.length; ++q) {
                const int visible = mask == Causal ? past + q + 1 : mLength;
                for (int h = 0; h < mHeads; ++h) {
                    const int outputOffset = ((b * input.length + q) * mHeads + h) * mDim;
                    const int kh = h / (mHeads / mKvHeads);
                    for (int d = 0; d < mDim; ++d) {
                        const float x = physical(input.query[outputOffset + d]);
                        query[d] = faTc && (quantization & QuantQ) ? fp8(x) : x;
                    }
                    for (int k = 0; k < visible; ++k) {
                        const int offset = ((k * mBatch + b) * mKvHeads + kh) * mDim;
                        float dot = 0.0f;
                        for (int d = 0; d < mDim; ++d) {
                            dot += query[d] * key[offset + d];
                        }
                        scores[k] = dot * (faTc ? scaleLog2 : scale);
                        if (mask == Dense) {
                            scores[k] += maskBias(b, q, k);
                        }
                    }
                    std::fill(numerator.begin(), numerator.end(), 0.0f);
                    float denominator = 0.0f;
                    if (faTc) {
                        float maximum = -std::numeric_limits<float>::infinity();
                        const int kvBlock = (mDim <= 128 && mLength >= 1024) ? 64 : 32;
                        // Keep the online denominator unquantized so FP8 P rounding only affects PV.
                        for (int block = 0; block < visible; block += kvBlock) {
                            const int end = std::min(block + kvBlock, visible);
                            float newMaximum = maximum;
                            for (int k = block; k < end; ++k) {
                                newMaximum = std::max(newMaximum, scores[k]);
                            }
                            const float factor = block == 0 ? 0.0f : exp2f(maximum - newMaximum);
                            denominator *= factor;
                            for (int d = 0; d < mDim; ++d) {
                                numerator[d] *= factor;
                            }
                            float blockSum = 0.0f;
                            for (int k = block; k < end; ++k) {
                                const float p = exp2f(scores[k] - newMaximum);
                                blockSum += p;
                                const float operand = quantization & QuantP ? fp8(p) : p;
                                const int offset = ((k * mBatch + b) * mKvHeads + kh) * mDim;
                                for (int d = 0; d < mDim; ++d) {
                                    numerator[d] += operand * value[offset + d];
                                }
                            }
                            denominator += blockSum;
                            maximum = newMaximum;
                        }
                    } else {
                        const float maximum = *std::max_element(scores.begin(), scores.begin() + visible);
                        for (int k = 0; k < visible; ++k) {
                            scores[k] = expf(scores[k] - maximum);
                            denominator += scores[k];
                        }
                        for (int k = 0; k < visible; ++k) {
                            float p = scores[k] / denominator;
                            p = halfP ? half(p) : p;
                            const int offset = ((k * mBatch + b) * mKvHeads + kh) * mDim;
                            for (int d = 0; d < mDim; ++d) {
                                numerator[d] += p * value[offset + d];
                            }
                        }
                        denominator = 1.0f;
                    }
                    for (int d = 0; d < mDim; ++d) {
                        output[outputOffset + d] = physical(numerator[d] / denominator);
                    }
                }
            }
        }
        return output;
    }

    static float tolerance(float value) { return 0.001f + 0.002f * fabsf(value); }
    static Error error(const std::vector<float>& actual, const std::vector<float>& expected) {
        Error result;
        double squaredError = 0.0, squaredExpected = 0.0;
        for (size_t i = 0; i < expected.size(); ++i) {
            if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) {
                result.finite = false;
                result.maximum = std::numeric_limits<float>::infinity();
                result.worst = i;
                ++result.rejected;
                continue;
            }
            const float diff = fabsf(actual[i] - expected[i]);
            if (diff > result.maximum) {
                result.maximum = diff;
                result.worst = i;
            }
            result.rejected += diff > tolerance(expected[i]);
            squaredError += (double)diff * diff;
            squaredExpected += (double)expected[i] * expected[i];
        }
        result.relativeL2 = result.finite ? sqrt(squaredError / std::max(squaredExpected, 1.0e-30))
                                          : std::numeric_limits<double>::infinity();
        return result;
    }
    bool rejectCounterfactual(const std::vector<float>& actual, const std::vector<float>& expected,
                              const std::vector<float>& wrong, const char* name, const char* tag) const {
        size_t separated = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            separated += fabsf(expected[i] - wrong[i]) > tolerance(expected[i]) + tolerance(wrong[i]);
        }
        const auto result = error(actual, wrong);
        MNN_PRINT("  %s reject %s: max_error=%.8g relL2=%.8g rejected=%zu separated=%zu\n", tag, name, result.maximum,
                  result.relativeL2, result.rejected, separated);
        return result.finite && separated >= 3 && result.rejected >= 3;
    }
    bool compare(VARP output, const Input& input, MaskMode mask, bool faTc, const char* tag) const {
        auto logical = mOutputC4 ? _Convert(output, NCHW) : output;
        auto info = logical->getInfo();
        if (info == nullptr || info->size != input.query.size()) {
            MNN_ERROR("attention_fp8 %s: output size mismatch\n", tag);
            return false;
        }
        const float* ptr = logical->readMap<float>();
        if (ptr == nullptr) {
            MNN_ERROR("attention_fp8 %s: output mapping failed\n", tag);
            return false;
        }
        std::vector<float> actual(ptr, ptr + input.query.size());
        logical->unMap();
        auto expected = reference(input, mask, faTc, faTc ? QuantKV | QuantQ | QuantP : QuantKV);
        auto result = error(actual, expected);
        bool halfP = false;
        if (result.finite && result.rejected != 0 && !faTc && mHalf) {
            auto rounded = reference(input, mask, false, QuantKV, true);
            const auto roundedError = error(actual, rounded);
            MNN_PRINT("attention_fp8 %s: float-P max_error=%.8g relL2=%.8g; half-P max_error=%.8g relL2=%.8g\n", tag,
                      result.maximum, result.relativeL2, roundedError.maximum, roundedError.relativeL2);
            if (roundedError.finite && roundedError.rejected == 0) {
                halfP = true;
                expected.swap(rounded);
                result = roundedError;
            }
        }
        MNN_PRINT("attention_fp8 %s: precision=%d expected_path=%s P=%s past=%d "
                  "max_error=%.8g relL2=%.8g rejected=%zu\n", tag,
                  mPrecision, faTc ? "FA-TC(FP8-Q/KV/P)"
                                   : (mHalf ? "fallback(FP16-Q/decoded-FP8-KV)"
                                            : "fallback(FP32-Q/decoded-FP8-KV)"),
                  faTc ? "E4M3" : (halfP ? "FP16" : "FP32"), mLength - input.length, result.maximum,
                  result.relativeL2, result.rejected);
        bool correct = rejectCounterfactual(actual, expected, reference(input, mask, faTc, QuantQ | QuantP, halfP),
                                            "unquantized KV", tag);
        if (faTc) {
            correct &= rejectCounterfactual(actual, expected, reference(input, mask, true, QuantKV | QuantP),
                                            "unquantized Q", tag);
            correct &= rejectCounterfactual(actual, expected, reference(input, mask, true, QuantKV | QuantQ),
                                            "unquantized P", tag);
        }
        if (!result.finite || result.rejected != 0) {
            MNN_ERROR("attention_fp8 %s: index=%zu actual=%.8g expected=%.8g atol=0.001 rtol=0.002\n", tag,
                      result.worst, actual[result.worst], expected[result.worst]);
            return false;
        }
        return correct;
    }
    bool forward(const std::shared_ptr<Module>& module, SequenceStatePolicy& meta, const Input& input, MaskMode mask, bool check,
                 const char* tag) {
        meta.setAppend(input.length);
        append(input);
        auto outputs = module->onForward({tensor(input.query, {mBatch, input.length, mHeads, mDim}),
                                          tensor(input.key, {mBatch, input.length, mKvHeads, mDim}), valueTensor(input),
                                          maskTensor(input.length, mask)});
        if (outputs.empty() || outputs[0] == nullptr) {
            MNN_ERROR("attention_fp8 %s: no output\n", tag);
            return false;
        }
        const bool faTc = mFaTcEnabled && mask == Causal && input.length >= 64 &&
                          (mBatch * mKvHeads * mDim) % 128 == 0 &&
                          (mDim == 64 || mDim == 128 || mDim == 256);
        const bool correct =
            check ? compare(outputs[0], input, mask, faTc, tag) : outputs[0]->readMap<float>() != nullptr;
        if (!check && correct) {
            outputs[0]->unMap();
        }
        if (meta.sync() != MNN::SequenceStateError::None || meta.currentLength != mLength) {
            MNN_ERROR("attention_fp8 %s: metadata/history length mismatch\n", tag);
            return false;
        }
        return correct;
    }
    bool runOne(int batch, int length, int heads, int dim, bool valueC4, bool outputC4, MaskMode mask, bool edges,
                const char* tag, int kvHeads = 2) {
        reset(batch, heads, dim, valueC4, outputC4);
        mKvHeads = kvHeads;
        auto context = MNN::makeSequenceContext();
        auto& meta = *context->get<SequenceStatePolicy>();
        auto module = _makeAttentionModule(15, outputC4, false, -1, context);
        return module != nullptr && forward(module, meta, generate(length, 0, edges), mask, true, tag);
    }
    bool runIncremental(int heads, int dim = 64, int prefillLength = 64) {
        reset(2, heads, dim, true, true);
        auto context = MNN::makeSequenceContext();
        auto& meta = *context->get<SequenceStatePolicy>();
        auto module = _makeAttentionModule(15, true, false, -1, context);
        if (module == nullptr || !forward(module, meta, generate(prefillLength, 0), Causal, true, "incremental prefill B2")) {
            return false;
        }
        for (int step = 0; step < 70; ++step) {
            const bool check = step == 0 || step == 1 || step == 30 || step == 31 || step >= 62;
            const auto tag = std::string("incremental decode ") + std::to_string(step);
            if (!forward(module, meta, generate(1, prefillLength + step), Causal, check, tag.c_str())) {
                return false;
            }
        }
        if (!forward(module, meta, generate(64, prefillLength + 70), Causal, true, "continuation64 B2")) {
            return false;
        }
        meta.erase(meta.currentLength - 48, 32);
        compact(48, 16);
        return forward(module, meta, generate(3, prefillLength + 134), Causal, true, "remove48 reserve-tail16 B2");
    }
    bool runLongHistory(int dim) {
        reset(1, 4, dim, false, true);
        auto context = MNN::makeSequenceContext();
        auto& meta = *context->get<SequenceStatePolicy>();
        auto module = _makeAttentionModule(15, true, false, -1, context);
        // Only the continuation needs a quadratic reference; the prefix seeds the KV cache.
        return module != nullptr && forward(module, meta, generate(2048, 0), Causal, false, "long history prefix") &&
               forward(module, meta, generate(77, 2048), Causal, true, "S77 past2048 C4 output");
    }

    int mPrecision = 0;
    int mBatch = 1;
    int mHeads = 4;
    int mKvHeads = 2;
    int mDim = 64;
    int mLength = 0;
    bool mHalf = true;
    bool mFaTcEnabled = true;
    bool mValueC4 = false;
    bool mOutputC4 = false;
    std::vector<float> mPhysicalKey, mPhysicalValue, mKey, mValue;
};

MNNTestSuiteRegister(AttentionFp8Test, "metal/fp8/attention");
#endif

class AttentionKvCacheOOMTest : public MNNTestCase {
    static VARP scalarMask() {
        auto m = _Input({}, NCHW, halide_type_of<float>());
        m->writeMap<float>()[0] = 0.0f;
        return m;
    }

public:
    AttentionKvCacheOOMTest() = default;
    virtual ~AttentionKvCacheOOMTest() = default;

    virtual bool run(int precision) {
        auto status = MNNTestSuite::get()->pStaus;
        if (MNN_FORWARD_METAL != (MNNForwardType)status.forwardType) {
            MNNTestSuite::get()->skipped++;
            MNN_PRINT("\tskip: Metal-only case, backend=%d\n", status.forwardType);
            return true;
        }
        MNN::BackendConfig bnConfig;
        bnConfig.memory = (MNN::BackendConfig::MemoryMode)status.memory;
        bnConfig.precision = (MNN::BackendConfig::PrecisionMode)status.precision;
        bnConfig.power = (MNN::BackendConfig::PowerMode)status.power;
        auto exe = Executor::newExecutor((MNNForwardType)status.forwardType, bnConfig,
                                         status.thread > 0 ? status.thread : 1);
        std::shared_ptr<ExecutorScope> scope(new ExecutorScope(exe));

        const int savedNumHead = NumHead, savedKvNumHead = KvNumHead, savedHeadDim = HeadDim;
        NumHead = 8;
        KvNumHead = 8;
        HeadDim = 128;
        const int kRealSeq = 8;
        const size_t kClaimedSeq = 2000000000;

        attentionSequence().currentLength = 0;
        attentionSequence().clearErases();
        attentionSequence().setAppend(kClaimedSeq);
        auto module = _makeAttentionModule();
        bool pass = true;
        if (nullptr == module) {
            MNN_PRINT("\tattention_kv_oom: module load reported failure\n");
        } else {
            auto q = generateRandTensor(kRealSeq, NumHead, HeadDim, precision);
            auto k = generateRandTensor(kRealSeq, KvNumHead, HeadDim, precision);
            auto v = generateRandTensor(kRealSeq, KvNumHead, HeadDim, precision);
            auto outputs = module->onForward({vector_to_var(q), vector_to_var(k), vector_to_var(v), scalarMask()});
            if (!outputs.empty()) {
                MNN_PRINT("Error: attention_kv_oom produced %d output(s) after a failed kv alloc\n",
                          (int)outputs.size());
                pass = false;
            }
        }
        module.reset();
        attentionSequence().sync();
        attentionSequence().currentLength = 0;
        attentionSequence().clearErases();
        attentionSequence().setAppend(0);
        NumHead = savedNumHead;
        KvNumHead = savedKvNumHead;
        HeadDim = savedHeadDim;
        return pass;
    }
};
MNNTestSuiteRegister(AttentionKvCacheOOMTest, "op/attention_kv_oom");

class AttentionMetalDecodeEdgeTest : public AttentionDecodeTest {
    static VARP rowsPerBatchToVar(const std::vector<Tensor3>& perBatch) {
        const int batch = (int)perBatch.size();
        const int seq = (int)perBatch[0].size();
        const int heads = (int)perBatch[0][0].size();
        const int hd = (int)perBatch[0][0][0].size();
        auto var = _Input({batch, seq, heads, hd}, NCHW, halide_type_of<float>());
        float* ptr = var->writeMap<float>();
        for (int b = 0; b < batch; ++b) {
            for (int s = 0; s < seq; ++s) {
                for (int h = 0; h < heads; ++h) {
                    ::memcpy(ptr + ((b * seq + s) * heads + h) * hd, perBatch[b][s][h].data(), hd * sizeof(float));
                }
            }
        }
        return var;
    }

    static Tensor3 genSeededRows(int seq, int heads, int hd, int seed, float amp) {
        Tensor3 out(seq, std::vector<std::vector<float>>(heads, std::vector<float>(hd)));
        for (int s = 0; s < seq; ++s) {
            for (int h = 0; h < heads; ++h) {
                for (int d = 0; d < hd; ++d) {
                    int v = ((s * 37 + h * 17 + d * 13 + seed * 97) % 29) - 14;
                    out[s][h][d] = amp * (float)v / 14.0f;
                }
            }
        }
        return out;
    }

    bool runMultiBatchOrOddCase(int numHead, int kvNumHead, int headDim, int batch, int prefill, int steps,
                                int quantMode, bool outputC4, const char* tag) {
        NumHead = numHead;
        KvNumHead = kvNumHead;
        HeadDim = headDim;
        const int total = prefill + steps;
        const float amp = (quantMode == 11) ? 0.5f : 0.8f;

        std::vector<Tensor3> keys(batch), values(batch), pqs(batch), prefKeys(batch), prefVals(batch);
        std::vector<std::shared_ptr<NaiveAttention>> refs(batch);
        for (int b = 0; b < batch; ++b) {
            keys[b] = genSeededRows(total, kvNumHead, headDim, 100 + b * 31, amp);
            values[b] = genSeededRows(total, kvNumHead, headDim, 200 + b * 47, amp);
            pqs[b] = genSeededRows(prefill, numHead, headDim, 300 + b * 53, amp);
            prefKeys[b] = Tensor3(keys[b].begin(), keys[b].begin() + prefill);
            prefVals[b] = Tensor3(values[b].begin(), values[b].begin() + prefill);
            refs[b].reset(new NaiveAttention);
            refs[b]->appendHistory(prefKeys[b], prefVals[b], prefill);
        }

        std::shared_ptr<Module> module;
        if (quantMode == 11) {
            module = _makeAttentionModuleQuant(8, outputC4, 1.0f, 1.0f / 127.0f, 1.0f, 1.0f / 127.0f);
        } else {
            module = _makeAttentionModule(quantMode, outputC4);
        }
        if (!module) {
            MNN_PRINT("Error: %s failed to build module\n", tag);
            return false;
        }
        attentionSequence().currentLength = 0;
        attentionSequence().clearErases();
        if (prefill > 0) {
            attentionSequence().setAppend(prefill);
            auto prefOut = module->onForward({rowsPerBatchToVar(pqs), rowsPerBatchToVar(prefKeys),
                                              rowsPerBatchToVar(prefVals), _scalarMask()});
            if (prefOut.empty()) {
                MNN_PRINT("Error: %s prefill failed\n", tag);
                return false;
            }
            attentionSequence().sync();
        }

        std::vector<std::vector<int>> noMask;
        const float tolAbs = (quantMode != 0) ? 0.04f : 0.008f;
        const float tolRel = (quantMode != 0) ? 0.15f : 0.05f;
        for (int s = 0; s < steps; ++s) {
            std::vector<Tensor3> q1(batch), k1(batch), v1(batch), exp(batch);
            for (int b = 0; b < batch; ++b) {
                q1[b] = genSeededRows(1, numHead, headDim, 400 + b * 71 + s * 19, amp);
                k1[b] = Tensor3(keys[b].begin() + prefill + s, keys[b].begin() + prefill + s + 1);
                v1[b] = Tensor3(values[b].begin() + prefill + s, values[b].begin() + prefill + s + 1);
                exp[b] = refs[b]->onExecute(q1[b], k1[b], v1[b], noMask, 1);
            }
            attentionSequence().setAppend(1);
            auto outs = module->onForward(
                {rowsPerBatchToVar(q1), rowsPerBatchToVar(k1), rowsPerBatchToVar(v1), _scalarMask()});
            attentionSequence().sync();
            if (outs.empty()) {
                MNN_PRINT("Error: %s decode step %d returned empty\n", tag, s);
                return false;
            }
            const float* gotPtr = outs[0]->readMap<float>();
            if (gotPtr == nullptr) {
                MNN_PRINT("Error: %s decode step %d null map\n", tag, s);
                return false;
            }
            const int totalC = numHead * headDim;
            for (int b = 0; b < batch; ++b) {
                for (int h = 0; h < numHead; ++h) {
                    for (int d = 0; d < headDim; ++d) {
                        float got = 0.0f;
                        if (outputC4) {
                            const int c = h * headDim + d;
                            got = gotPtr[((c / 4) * batch + b) * 4 + (c % 4)];
                        } else {
                            got = gotPtr[(b * numHead + h) * headDim + d];
                        }
                        const float refVal = exp[b][0][h][d];
                        const float diff = fabsf(got - refVal);
                        if (!std::isfinite(got) || (diff > tolAbs && diff > tolRel * fabsf(refVal))) {
                            MNN_PRINT("Error: %s step=%d b=%d h=%d d=%d got=%f exp=%f (totalC=%d)\n", tag, s, b, h, d,
                                      got, refVal, totalC);
                            return false;
                        }
                    }
                }
            }
        }
        return true;
    }

public:
    virtual ~AttentionMetalDecodeEdgeTest() = default;
    virtual bool run(int precision) override {
        auto status = MNNTestSuite::get()->pStaus;
        if (MNN_FORWARD_METAL != (MNNForwardType)status.forwardType) {
            MNNTestSuite::get()->skipped++;
            MNN_PRINT("\tskip: Metal-only case, backend=%d\n", status.forwardType);
            return true;
        }
        ShapeGuard guard;
        bool pass = true;
        // Multi-batch KV cache decode with distinct per-batch streams, including
        // expansion across mExpandChunk (64) and dynamic/static KV quantization.
        pass &= runMultiBatchOrOddCase(8, 4, 64, 2, 8, 4, 0, true, "b2 float c4");
        pass &= runMultiBatchOrOddCase(8, 4, 64, 2, 60, 8, 0, false, "b2 float grow");
        pass &= runMultiBatchOrOddCase(8, 4, 64, 2, 60, 8, 10, false, "b2 dyn quant grow");
        pass &= runMultiBatchOrOddCase(8, 4, 64, 2, 8, 4, 11, false, "b2 static quant");
        // Odd / non-4-aligned head_dim exercising decode_qk scalar path and
        // decode_qkv_c2 odd-tail guard with unaligned KV lengths.
        pass &= runMultiBatchOrOddCase(4, 2, 5, 1, 3, 5, 0, false, "odd hd5");
        pass &= runMultiBatchOrOddCase(4, 2, 5, 1, 3, 5, 0, true, "odd hd5 c4");
        pass &= runMultiBatchOrOddCase(4, 2, 7, 1, 3, 5, 10, true, "odd hd7 dyn quant c4");
        // FA-TC FATC_WM=1 (BQ=16) and FATC_WM=2 (BQ=32) causal prefill paths
        // (small tg64 < 16 and headDim=256 WN=2) followed by decode steps.
        pass &= runMultiBatchOrOddCase(4, 2, 128, 1, 64, 2, 8, false, "fatc wm1 h4 d128");
        pass &= runMultiBatchOrOddCase(8, 2, 128, 1, 64, 2, 8, false, "fatc wm2 h8 d128");
        pass &= runMultiBatchOrOddCase(4, 2, 64,  1, 96, 2, 8, false, "fatc wm2 h4 seq96 d64");
        pass &= runMultiBatchOrOddCase(8, 2, 256, 1, 64, 2, 8, false, "fatc wn2 wm1 d256");
        return pass;
    }
};
MNNTestSuiteRegister(AttentionMetalDecodeEdgeTest, "op/attention_decode_edge_metal");
MNNTestSuiteRegister(AttentionC4PrefillTest, "op/attention_prefill_paths/c4");

// CPU FlashAttention INT8 Value KV cache (ATTENTION_OPTION = 10) expansion and rollback coverage.
// Unlike AttentionKvBlockBoundaryTest::runFlashOnOffDiff (which compares flash on/off for unanchored
// inputs), anchoring the first two rows to [0.2, 2.2] fixes the per-channel quantization step at
// ~0.0078 (error <= ~0.005), making direct comparison against the fp32 NaiveAttention reference tight
// while keeping both per-channel scale and bias strongly non-zero.
class AttentionInt8ValueKVCacheTest : public AttentionKvBlockBoundaryTest {
    static Tensor3 genPositiveValueRows(int startId, int len, bool anchorRange = true) {
        Tensor3 v(len, std::vector<std::vector<float>>(KvNumHead, std::vector<float>(HeadDim)));
        for (int j = 0; j < len; ++j) {
            for (int h = 0; h < KvNumHead; ++h) {
                for (int d = 0; d < HeadDim; ++d) {
                    if (anchorRange && j == 0) {
                        v[j][h][d] = 0.2f;
                    } else if (anchorRange && j == 1) {
                        v[j][h][d] = 2.2f;
                    } else {
                        uint32_t hval = _kvbHash((uint32_t)(startId + j) + 7919u, (uint32_t)h + 31u, (uint32_t)d);
                        v[j][h][d] = 0.2f + (float)(hval % 2001u) / 1000.0f;
                    }
                }
            }
        }
        return v;
    }

    // scoped=true mirrors the LLM engine: the step runs inside a StepScope, so the KV cache keeps
    // reporting the pre-step logical length until the scope commits.
    static VARP forwardStep(const std::shared_ptr<Module>& module, MNN::SequenceStatePolicy& seq, Tensor3& q, Tensor3& k, Tensor3& v,
                            int removeLen = 0, bool valueC4 = false, bool scoped = false) {
        seq.setEraseTail((size_t)removeLen);
        seq.setAppend((int)k.size());
        VARP vVar = valueC4 ? vector_to_c4_value(v) : vector_to_var(v);
        if (!scoped) {
            auto outs = module->onForward({vector_to_var(q), vector_to_var(k), vVar, scalarMask()});
            if (outs.empty() || !outs[0].get()) {
                return nullptr;
            }
            seq.sync();
            return outs[0];
        }
        MNN::StepScope scope;
        if (seq.prepare(scope) != MNN::SequenceStateError::None || !scope.beginExecution()) {
            return nullptr;
        }
        auto outs = module->onForward({vector_to_var(q), vector_to_var(k), vVar, scalarMask()});
        if (outs.empty() || !outs[0].get() || outs[0]->readMap<float>() == nullptr) {
            scope.fail();
            return nullptr;
        }
        outs[0]->unMap();
        if (!scope.commit()) {
            return nullptr;
        }
        return outs[0];
    }

    static bool checkRowAgainstRef(VARP outVar, int rowIdx, const std::vector<std::vector<float>>& expectedRow,
                                   const char* tag, int stepOrProbe) {
        const float* gotPtr = outVar->readMap<float>();
        if (gotPtr == nullptr) {
            MNN_ERROR("Error: %s failed to map output\n", tag);
            return false;
        }
        const size_t base = (size_t)rowIdx * NumHead * HeadDim;
        for (int h = 0; h < NumHead; ++h) {
            for (int d = 0; d < HeadDim; ++d) {
                const float got = gotPtr[base + (size_t)h * HeadDim + d];
                const float exp = expectedRow[h][d];
                const float diff = fabsf(got - exp);
                if (!std::isfinite(got) || (diff > 0.03f && diff > 0.12f * fabsf(exp))) {
                    MNN_ERROR("Error: %s mismatch at step/probe=%d [h=%d][d=%d]: got=%f exp=%f\n", tag, stepOrProbe, h,
                              d, got, exp);
                    outVar->unMap();
                    return false;
                }
            }
        }
        outVar->unMap();
        return true;
    }

    static bool runDecodeProbes(const std::shared_ptr<Module>& module, MNN::SequenceStatePolicy& seq, NaiveAttention& ref,
                                const Tensor3& liveKey, const Tensor3& nextK, const Tensor3& nextV, int startIdx,
                                const std::vector<int>& probes, bool valueC4, const char* tag, bool scoped = false) {
        std::vector<std::vector<int>> noMask;
        for (size_t i = 0; i < probes.size(); ++i) {
            auto q1 = genProbeQuery(liveKey, probes[i]);
            Tensor3 k1(nextK.begin() + startIdx + (int)i, nextK.begin() + startIdx + (int)i + 1);
            Tensor3 v1(nextV.begin() + startIdx + (int)i, nextV.begin() + startIdx + (int)i + 1);
            auto exp = ref.onExecute(q1, k1, v1, noMask, 1);
            auto out = forwardStep(module, seq, q1, k1, v1, 0, valueC4, scoped);
            if (!out.get() || !checkRowAgainstRef(out, 0, exp[0], tag, probes[i])) {
                return false;
            }
        }
        return true;
    }

    static bool runRollbackCase(int initLen, int removeLen, int addLen, int seedBase, const std::vector<int>& probes,
                                const char* tag, bool scoped = false) {
        auto kInit = genKeyRows(initLen, seedBase);
        auto vInit = genPositiveValueRows(seedBase, initLen);
        auto kNew = genKeyRows(addLen + (int)probes.size(), seedBase + 6000);
        auto vNew = genPositiveValueRows(seedBase + 6000, addLen + (int)probes.size(), false);

        auto metaCtx = MNN::makeSequenceContext();
        auto& seq = *metaCtx->get<MNN::SequenceStatePolicy>();
        auto module = _makeAttentionModule(10, false, false, -1, metaCtx);
        if (!module) {
            MNN_ERROR("Error: %s failed to build module\n", tag);
            return false;
        }
        NaiveAttention ref;
        auto pq = genPrefillQuery(initLen);
        ref.appendHistory(kInit, vInit, initLen);
        if (!forwardStep(module, seq, pq, kInit, vInit, 0, false, scoped).get()) {
            MNN_ERROR("Error: %s prefill failed\n", tag);
            return false;
        }
        auto qAdd = genPrefillQuery(addLen);
        Tensor3 kAdd(kNew.begin(), kNew.begin() + addLen);
        Tensor3 vAdd(vNew.begin(), vNew.begin() + addLen);
        ref.rollback(removeLen);
        ref.appendHistory(kAdd, vAdd, addLen);
        if (!forwardStep(module, seq, qAdd, kAdd, vAdd, removeLen, false, scoped).get()) {
            MNN_ERROR("Error: %s rollback+add failed\n", tag);
            return false;
        }
        Tensor3 liveKey(kInit.begin(), kInit.begin() + (initLen - removeLen));
        liveKey.insert(liveKey.end(), kNew.begin(), kNew.end());
        return runDecodeProbes(module, seq, ref, liveKey, kNew, vNew, addLen, probes, false, tag, scoped);
    }

    // Bug A: valueC4 multi-turn expansion {10, 130} plus non-64-aligned +3 stepping (never self-heals).
    bool testAppend() {
        bool ok = true;
        // 1. valueC4 path: {10, 130} probing Block 2 (130) and Block 0 (5).
        {
            const std::vector<int> turns = {10, 130};
            const std::vector<int> probes = {130, 5};
            auto allK = genKeyRows(140 + (int)probes.size(), 0);
            auto allV = genPositiveValueRows(0, 140 + (int)probes.size());
            auto metaCtx = MNN::makeSequenceContext();
            auto& seq = *metaCtx->get<MNN::SequenceStatePolicy>();
            auto module = _makeAttentionModule(10, false, false, -1, metaCtx);
            if (!module) {
                MNN_ERROR("Error: int8v append {10,130} valueC4 failed to build module\n");
                ok = false;
            } else {
                NaiveAttention ref;
                int offset = 0;
                bool stepOk = true;
                for (int len : turns) {
                    auto pq = genPrefillQuery(len);
                    Tensor3 kSlice(allK.begin() + offset, allK.begin() + offset + len);
                    Tensor3 vSlice(allV.begin() + offset, allV.begin() + offset + len);
                    ref.appendHistory(kSlice, vSlice, len);
                    if (!forwardStep(module, seq, pq, kSlice, vSlice, 0, true).get()) {
                        MNN_ERROR("Error: int8v append {10,130} valueC4 forward failed\n");
                        stepOk = false;
                        break;
                    }
                    offset += len;
                }
                if (!stepOk || !runDecodeProbes(module, seq, ref, allK, allK, allV, offset, probes, true,
                                                "int8v append {10,130} valueC4")) {
                    ok = false;
                }
            }
        }
        // 2. Non-aligned +3 multi-token stepping across blocks 0..2 (kv = 10 -> 160).
        const int initLen = 10;
        const int stepLen = 3;
        const int numSteps = 50;
        const int total = initLen + numSteps * stepLen;
        auto allK = genKeyRows(total, 1000);
        auto allV = genPositiveValueRows(1000, total);
        auto metaCtx = MNN::makeSequenceContext();
        auto& seq = *metaCtx->get<MNN::SequenceStatePolicy>();
        auto module = _makeAttentionModule(10, false, false, -1, metaCtx);
        if (!module) {
            MNN_ERROR("Error: int8v append +3 stepping failed to build module\n");
            return false;
        }
        NaiveAttention ref;
        {
            auto pq = genPrefillQuery(initLen);
            Tensor3 k0(allK.begin(), allK.begin() + initLen);
            Tensor3 v0(allV.begin(), allV.begin() + initLen);
            ref.appendHistory(k0, v0, initLen);
            if (!forwardStep(module, seq, pq, k0, v0).get()) {
                MNN_ERROR("Error: int8v append +3 stepping prefill failed\n");
                return false;
            }
        }
        int offset = initLen;
        for (int step = 0; step < numSteps; ++step) {
            Tensor3 kStep(allK.begin() + offset, allK.begin() + offset + stepLen);
            Tensor3 vStep(allV.begin() + offset, allV.begin() + offset + stepLen);
            auto qStep = genPrefillQuery(stepLen);
            const int kvAfter = offset + stepLen;
            const bool verifyStep = (kvAfter >= 130) && (step % 5 == 0 || kvAfter == total);
            if (verifyStep) {
                const int probeTarget = (step % 2 == 0) ? (kvAfter - 1) : 5;
                qStep[stepLen - 1] = genProbeQuery(allK, probeTarget)[0];
            }
            auto out = forwardStep(module, seq, qStep, kStep, vStep);
            if (!out.get()) {
                MNN_ERROR("Error: int8v append +3 stepping forward failed at step=%d\n", step);
                return false;
            }
            if (verifyStep) {
                std::vector<std::vector<int>> causalMask(stepLen, std::vector<int>(kvAfter, 1));
                for (int i = 0; i < stepLen; ++i) {
                    for (int j = offset + i + 1; j < kvAfter; ++j) {
                        causalMask[i][j] = 0;
                    }
                }
                auto exp = ref.onExecute(qStep, kStep, vStep, causalMask, stepLen);
                if (!checkRowAgainstRef(out, stepLen - 1, exp[stepLen - 1], "int8v append +3 stepping", kvAfter)) {
                    ok = false;
                    break;
                }
            } else {
                ref.appendHistory(kStep, vStep, stepLen);
            }
            offset += stepLen;
        }
        return ok;
    }

    // Bug B: same-block, cross-block, and exact block-boundary rollbacks without buffer expansion.
    bool testRollback() {
        bool ok = runRollbackCase(40, 20, 10, 2000, {5, 25}, "int8v rollback same-block");
        ok = runRollbackCase(130, 65, 10, 2200, {5, 68}, "int8v rollback cross-block") && ok;
        ok = runRollbackCase(130, 66, 10, 2400, {5, 66}, "int8v rollback block-boundary") && ok;
        return ok;
    }

    // Combined Bug A + B: simultaneous expand+rollback in one KV prepare() step, plus speculative +4/-2+1 loop.
    bool testSpeculative() {
        bool ok = runRollbackCase(40, 20, 120, 3000, {5, 135}, "int8v expand+rollback same realloc");
        const int initLen = 10;
        const int cycles = 22; // net +3 per cycle -> kv grows from 10 to 76, crossing the first block boundary
        auto metaCtx = MNN::makeSequenceContext();
        auto& seq = *metaCtx->get<MNN::SequenceStatePolicy>();
        auto module = _makeAttentionModule(10, false, false, -1, metaCtx);
        if (!module) {
            return false;
        }
        NaiveAttention ref;
        Tensor3 liveKey;
        int seedCounter = 20000;
        {
            auto k0 = genKeyRows(initLen, seedCounter);
            auto v0 = genPositiveValueRows(seedCounter, initLen);
            seedCounter += initLen;
            auto pq = genPrefillQuery(initLen);
            ref.appendHistory(k0, v0, initLen);
            liveKey.insert(liveKey.end(), k0.begin(), k0.end());
            if (!forwardStep(module, seq, pq, k0, v0).get()) {
                return false;
            }
        }
        std::vector<std::vector<int>> noMask;
        for (int c = 0; c < cycles; ++c) {
            auto kDraft = genKeyRows(4, seedCounter);
            auto vDraft = genPositiveValueRows(seedCounter, 4, false);
            seedCounter += 4;
            auto qDraft = genPrefillQuery(4);
            ref.appendHistory(kDraft, vDraft, 4);
            liveKey.insert(liveKey.end(), kDraft.begin(), kDraft.end());
            if (!forwardStep(module, seq, qDraft, kDraft, vDraft).get()) {
                return false;
            }
            auto kCommit = genKeyRows(1, seedCounter);
            auto vCommit = genPositiveValueRows(seedCounter, 1, false);
            seedCounter += 1;
            ref.rollback(2);
            liveKey.resize(liveKey.size() - 2);
            liveKey.push_back(kCommit[0]);
            const int probeTarget = (c % 2 == 0) ? ((int)liveKey.size() - 1) : 5;
            auto qCommit = genProbeQuery(liveKey, probeTarget);
            auto commitOut = forwardStep(module, seq, qCommit, kCommit, vCommit, 2);
            if (!commitOut.get()) {
                return false;
            }
            if (c % 5 == 0 || c == cycles - 1) {
                auto exp = ref.onExecute(qCommit, kCommit, vCommit, noMask, 1);
                if (!checkRowAgainstRef(commitOut, 0, exp[0], "int8v speculative +4/-2+1 loop", (int)liveKey.size())) {
                    ok = false;
                    break;
                }
            } else {
                ref.appendHistory(kCommit, vCommit, 1);
            }
        }
        return ok;
    }

    // StepScope steps (as the LLM engine runs them) where prepare() re-allocates or grows the storage
    // while logicalLength() still reports the pre-step length.
    bool testScopedStep() {
        // Full reset 130 -> 0 (+10) re-allocates a smaller cache; rollback must stay inside it.
        bool ok = runRollbackCase(130, 130, 10, 4000, {5, 9}, "int8v scoped full reset realloc", true);
        // Partial rollback to mid-block 1 plus growth: the grown cache still holds the stale rows.
        ok = runRollbackCase(130, 30, 150, 4200, {5, 99, 120}, "int8v scoped rollback+grow mid-block", true) && ok;
        return ok;
    }

public:
    virtual ~AttentionInt8ValueKVCacheTest() = default;
    virtual bool run(int precision) override {
        MNNTEST_CPU_ONLY();
        ShapeGuard guard;
        NumHead = 8;
        KvNumHead = 2;
        HeadDim = 128;
        bool ok = testAppend();
        ok = testRollback() && ok;
        ok = testSpeculative() && ok;
        ok = testScopedStep() && ok;
        return ok;
    }
};
MNNTestSuiteRegister(AttentionInt8ValueKVCacheTest, "op/attention_int8_v_kvcache");
#endif
