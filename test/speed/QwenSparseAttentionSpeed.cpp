//
//  QwenSparseAttentionSpeed.cpp
//  MNNTests
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//
//  QSA-op-only speed benchmark at Qwen4-Exp indexed-attention shapes:
//  q=16 / kv=2 / headDim=256, indexer 4 heads x 128 dim, compress_ratio=4,
//  token_budget=2048, partial rope 64. Eight indexed layers share one forward
//  so the per-forward Express/Session cost is amortized as in the real model.
//
//  Usage:
//    ./run_test.out speed/QsaDecode 0 2 4   # CPU, fp16, 4 threads
//    ./run_test.out speed/QsaDecode 1 2     # Metal, fp16
//    MNN_QSA_CTX=4096 MNN_QSA_ROUNDS=5 ./run_test.out speed/QsaDecode 1 2
//
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include <MNN/AutoTime.hpp>
#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <vector>
#include "MNNTestSuite.h"
#include "RuntimeAttr.hpp"
#include "MNN_generated.h"
#include "core/StatePolicies.hpp"

using namespace MNN::Express;
using MNN::SequenceStatePolicy;

namespace {

static int kNumHead = 16;
static int kKvNumHead = 2;
static int kHeadDim = 256;
static int kIndexHead = 4;
static int kIndexDim = 128;
static int kRopeDim = 64;
static int kRatio = 4;
static int kBudget = 2048;
static int kLayerNum = 8;
static const std::shared_ptr<MNN::ModuleContext>& attentionContext() {
    static auto plan = MNN::makeSequenceContext();
    return plan;
}

static void selectShape() {
    if (auto v = std::getenv("MNN_QSA_LAYERS")) {
        kLayerNum = std::max(1, std::atoi(v));
    }
    if (auto v = std::getenv("MNN_QSA_BUDGET")) {
        kBudget = std::max(kRatio, std::atoi(v));
    }
}

static std::shared_ptr<Module> makeQsaModule(int layers) {
    auto Q = _Input(); Q->setName("Q");
    auto K = _Input(); K->setName("K");
    auto V = _Input(); V->setName("V");
    auto IQ = _Input(); IQ->setName("IQ");
    auto IK = _Input(); IK->setName("IK");
    auto IW = _Input(); IW->setName("IW");
    auto cos = _Input(); cos->setName("cos");
    auto sin = _Input(); sin->setName("sin");
    auto mask = _Input(); mask->setName("mask");
    std::vector<std::string> inNames = {"Q", "K", "V", "IQ", "IK", "IW", "cos", "sin", "mask"};
    std::vector<std::string> outNames;
    std::vector<VARP> outs;
    for (int i = 0; i < layers; ++i) {
        // Per-layer epsilon keeps the ops distinct under CSE without touching
        // the data flow (a bandwidth-bound op must not pay a guard read+write).
        std::shared_ptr<MNN::OpT> idxOp(new MNN::OpT);
        idxOp->type = MNN::OpType_SparseAttentionIndexer;
        idxOp->main.type = MNN::OpParameter_SparseAttentionIndexerParam;
        idxOp->main.value = new MNN::SparseAttentionIndexerParamT;
        auto idxParam = idxOp->main.AsSparseAttentionIndexerParam();
        idxParam->algorithm = MNN::SparseAttentionAlgorithm_QSA;
        idxParam->compress_ratio = kRatio;
        idxParam->token_budget = kBudget;
        idxParam->epsilon = 1e-6f + 1e-9f * (float)i;
        idxParam->kv_cache = true;
        auto sparseIndices = Variable::create(Expr::create(idxOp.get(), {IQ, IK, IW, cos, sin, mask}));

        std::shared_ptr<MNN::OpT> op(new MNN::OpT);
        op->type = MNN::OpType_Attention;
        op->main.type = MNN::OpParameter_AttentionParam;
        op->main.value = new MNN::AttentionParamT;
        auto param = op->main.AsAttentionParam();
        param->has_token_indices = true;
        param->kv_cache = true;
        auto out = Variable::create(Expr::create(op.get(), {Q, K, V, mask, sparseIndices}));
        out->setName("out_" + std::to_string(i));
        outNames.push_back(out->name());
        outs.emplace_back(out);
    }
    auto buffer = Variable::save(outs);
    auto status = MNNTestSuite::get()->pStaus;
    MNN::ScheduleConfig config;
    config.type = (MNNForwardType)status.forwardType;
    config.numThread = status.thread > 0 ? status.thread : 4;
    MNN::BackendConfig bnConfig;
    bnConfig.memory = (MNN::BackendConfig::MemoryMode)status.memory;
    bnConfig.precision = (MNN::BackendConfig::PrecisionMode)status.precision;
    bnConfig.power = (MNN::BackendConfig::PowerMode)status.power;
    config.backendConfig = &bnConfig;
    std::shared_ptr<Executor::RuntimeManager> rtmgr(Executor::RuntimeManager::createRuntimeManager(config));
    auto context = attentionContext();
    rtmgr->setHint(MNN::Interpreter::ATTENTION_OPTION, 8);
    return std::shared_ptr<Module>(rtmgr->getInside()->loadModule(inNames, outNames, {(uint8_t*)buffer.data(), buffer.size()}, rtmgr, nullptr, context));
}

static VARP makeInput(const std::vector<int>& shape, int period, int center, float scale, float bias = 0.0f) {
    auto input = _Input(shape, NCHW);
    const auto count = input->getInfo()->size;
    auto data = input->writeMap<float>();
    for (int i = 0; i < count; ++i) {
        data[i] = bias + (i % period - center) * scale;
    }
    input->unMap();
    return input * _Scalar<float>(1.0f);
}

static std::vector<VARP> makeInputs(int length) {
    auto mask = _Input({}, NCHW);
    mask->writeMap<float>()[0] = 0.0f;
    mask->unMap();
    return {makeInput({1, length, kNumHead, kHeadDim}, 17, 8, 0.02f),
            makeInput({1, length, kKvNumHead, kHeadDim}, 17, 8, 0.02f),
            makeInput({1, length, kKvNumHead, kHeadDim}, 17, 8, 0.02f),
            makeInput({1, length, kIndexHead, kIndexDim}, 17, 8, 0.02f),
            makeInput({1, length, kIndexDim}, 13, 6, 0.02f),
            makeInput({kIndexDim}, 5, 0, 0.01f, 1.0f),
            makeInput({1, length, kRopeDim}, 7, 3, 0.1f), makeInput({1, length, kRopeDim}, 7, 3, 0.1f), mask};
}

static int positiveEnv(const char* name, int fallback) {
    const char* value = std::getenv(name);
    return value ? std::max(1, std::atoi(value)) : fallback;
}

static bool benchmark(bool decode) {
    selectShape();
    const int length = decode ? positiveEnv("MNN_QSA_CTX", 4096) : positiveEnv("MNN_QSA_SEQ", 3072);
    const int rounds = positiveEnv("MNN_QSA_ROUNDS", 3);
    const int loops = decode ? 16 : 5;
    const auto prefill = makeInputs(length);
    const auto step = decode ? makeInputs(1) : prefill;
    float best = std::numeric_limits<float>::infinity();
    for (int round = 0; round < rounds; ++round) {
        attentionContext()->get<MNN::SequenceStatePolicy>()->currentLength = 0;
        attentionContext()->get<MNN::SequenceStatePolicy>()->setActions({});
        const auto module = makeQsaModule(kLayerNum);
        if (!module) {
            return false;
        }
        auto forward = [&](const std::vector<VARP>& inputs, int remove, int add) -> VARP {
            attentionContext()->get<MNN::SequenceStatePolicy>()->setEraseTail(remove);
            attentionContext()->get<MNN::SequenceStatePolicy>()->setAppend(add);
            auto outputs = module->onForward(inputs);
            if (outputs.empty() || !outputs.back().get()) {
                return nullptr;
            }
            attentionContext()->get<MNN::SequenceStatePolicy>()->sync();
            return outputs.back();
        };
        auto sync = [](VARP result) {
            if (!result.get() || !result->readMap<float>()) {
                return false;
            }
            result->unMap();
            return true;
        };
        auto runStep = [&]() {
            return forward(step, decode ? 0 : attentionContext()->get<MNN::SequenceStatePolicy>()->currentLength, decode ? 1 : length);
        };
        if (decode && !sync(forward(prefill, 0, length))) {
            return false;
        }
        for (int warmup = 0; warmup < 3; ++warmup) {
            if (!sync(runStep())) {
                return false;
            }
        }
        MNN::Timer timer;
        VARP last;
        for (int i = 0; i < loops; ++i) {
            last = runStep();
            if (!last.get()) {
                return false;
            }
        }
        if (!sync(last)) {
            return false;
        }
        const float ms = timer.durationInUs() / (1000.0f * loops * kLayerNum);
        best = std::min(best, ms);
        MNN_PRINT("r%d %s=%d per-layer=%.4f ms\n", round, decode ? "ctx" : "seq", length, ms);
    }
    MNN_PRINT("BEST %s=%d per-layer=%.4f ms\n", decode ? "ctx" : "seq", length, best);
    return true;
}

class QsaDecodeSpeedTest : public MNNTestCase {
    bool run(int precision) override { return benchmark(true); }
};

class QsaPrefillSpeedTest : public MNNTestCase {
    bool run(int precision) override { return benchmark(false); }
};

MNNTestSuiteRegister(QsaDecodeSpeedTest, "speed/QsaDecode");
MNNTestSuiteRegister(QsaPrefillSpeedTest, "speed/QsaPrefill");

} // namespace
#endif
