//
//  FusedProjTest.cpp
//  MNNTests
//
//  Tests for the export-time fused projection op (OpType_FusedLinear);
//  act_silu_mul selects the gate/up flavour.
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExecutorScope.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>
#include "MNNTestSuite.h"
#if MNN_METAL_ENABLED
#include "backend/metal/MetalEnv.hpp"
#endif
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
#include "MetalFp8Reference.hpp"
#endif
#include "TestUtils.h"
#include "core/MNNFileUtils.h"
#include "core/Backend.hpp"
#include "core/TensorUtils.hpp"

using namespace MNN;
using namespace MNN::Express;

static std::vector<float> packC4(const std::vector<float>& input, int seqLen, int channel) {
    std::vector<float> output(((channel + 3) / 4) * seqLen * 4, 0.0f);
    for (int t = 0; t < seqLen; ++t) {
        for (int c = 0; c < channel; ++c) {
            output[(c / 4) * seqLen * 4 + t * 4 + (c % 4)] = input[t * channel + c];
        }
    }
    return output;
}

static std::unique_ptr<Convolution2DT> makeConv(int ic, int oc, int seed) {
    std::unique_ptr<Convolution2DT> conv(new Convolution2DT);
    conv->common.reset(new Convolution2DCommonT);
    conv->common->kernelX     = 1;
    conv->common->kernelY     = 1;
    conv->common->inputCount  = ic;
    conv->common->outputCount = oc;
    conv->weight.resize(oc * ic);
    conv->bias.resize(oc);
    for (int i = 0; i < oc * ic; ++i) {
        conv->weight[i] = (float)(((i * 7 + seed * 13) % 17) - 8) * 0.021f;
    }
    for (int i = 0; i < oc; ++i) {
        conv->bias[i] = (float)(((i * 5 + seed * 3) % 11) - 5) * 0.013f;
    }
    return conv;
}

// x: [seq, ic] plain; w: [oc, ic]; b: [oc] → out: [seq, oc]
static void convRef(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b,
                    std::vector<float>& out, int seq, int ic, int oc) {
    out.assign(seq * oc, 0.0f);
    for (int t = 0; t < seq; ++t) {
        for (int o = 0; o < oc; ++o) {
            float sum = b[o];
            for (int i = 0; i < ic; ++i) {
                sum += w[o * ic + i] * x[t * ic + i];
            }
            out[t * oc + o] = sum;
        }
    }
}

static bool checkOut(VARP out, const std::vector<float>& expectedPlain, int seq, int channel, const char* tag) {
    auto expectedC4 = packC4(expectedPlain, seq, channel);
    auto info = out->getInfo();
    if (info == nullptr) {
        MNN_ERROR("FusedProj %s: null info\n", tag);
        return false;
    }
    if (info->dim.size() != 4 || info->dim[0] != seq || info->dim[1] != channel) {
        MNN_ERROR("FusedProj %s: bad shape\n", tag);
        return false;
    }
    if (!checkVector<float>(out->readMap<float>(), expectedC4.data(), expectedC4.size(), 0.002f)) {
        MNN_ERROR("FusedProj %s: value mismatch\n", tag);
        return false;
    }
    return true;
}

class ParallelProjectionTest : public MNNTestCase {
    bool run(int precision) override {
        auto type = static_cast<MNNForwardType>(MNNTestSuite::get()->pStaus.forwardType);
        const int seq = 3, ic = 8;
        auto x = _Input({seq, ic, 1, 1}, NC4HW4);
        x->setName("x");
        std::vector<float> data(seq * ic);
        for (int i = 0; i < seq * ic; ++i) data[i] = (i % 13 - 6) * 0.11f;
        auto packed = packC4(data, seq, ic);
        memcpy(x->writeMap<float>(), packed.data(), packed.size() * sizeof(float));
        std::vector<VARP> vars;
        std::vector<std::string> names;
        std::vector<std::vector<float>> reference(5);
        OpT group;
        group.type = OpType_FusedLinear;
        group.main.type = OpParameter_FusedLinearParam;
        group.main.value = new FusedLinearParamT;
        group.defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
        for (int i = 0; i < 5; ++i) {
            auto conv = makeConv(ic, ic, i + 1);
            convRef(data, conv->weight, conv->bias, reference[i], seq, ic, ic);
            group.main.AsFusedLinearParam()->convs.push_back(std::move(conv));
        }
        auto projections = Expr::create(&group, {x}, 5);
        for (int i = 0; i < 5; ++i) {
            auto out = Variable::create(projections, i);
            names.emplace_back("projection_" + std::to_string(i));
            out->setName(names.back());
            vars.push_back(out);
        }
        auto key = _Reshape(_Convert(vars[4], NCHW), {1, seq, ic});
        OpT indexer;
        indexer.type = OpType_SparseAttentionIndexer;
        indexer.main.type = OpParameter_SparseAttentionIndexerParam;
        indexer.main.value = new SparseAttentionIndexerParamT;
        indexer.main.AsSparseAttentionIndexerParam()->kv_cache = false;
        auto indices = Variable::create(Expr::create(&indexer, {
            _Reshape(key, {1, seq, 1, ic}), key, _Const(1.0f, {ic}), _Const(1.0f, {1, seq, ic}),
            _Const(0.0f, {1, seq, ic}), _Scalar<float>(0.0f)}));
        indices->setName("indices");
        vars.push_back(indices);
        names.push_back("indices");
        auto buffer = Variable::save(vars);
        BackendConfig config;
        config.precision = static_cast<BackendConfig::PrecisionMode>(precision);
        const int threads = MNNTestSuite::get()->pStaus.thread;
        auto executor = Executor::newExecutor(type, config, threads);
        ExecutorScope scope(executor);
        int fused = 0, separate = 0;
        executor->setCallBack([](const std::vector<Tensor*>&, const OperatorInfo*) { return true; },
            [&](const std::vector<Tensor*>& outputs, const OperatorInfo* op) {
                if (op->type() == "FusedLinear" && outputs.size() == 5) {
                    auto backend = TensorUtils::getDescribeOrigin(outputs[0])->getBackend();
                    if (backend && (backend->type() == type ||
                                    (type == MNN_FORWARD_CPU && backend->type() == MNN_FORWARD_CPU_EXTENSION))) {
                        ++fused;
                    }
                }
                if (op->type() == "Convolution") {
                    ++separate;
                }
                return true;
            });
        ScheduleConfig schedule;
        schedule.type = type;
        schedule.numThread = threads;
        schedule.backendConfig = &config;
        std::shared_ptr<Executor::RuntimeManager> rt(Executor::RuntimeManager::createRuntimeManager(schedule));
        rt->setMode(Interpreter::Session_Debug);
        Module::Config options;
        options.rearrange = true;
        std::shared_ptr<Module> module(Module::load({"x"}, names, (const uint8_t*)buffer.data(), buffer.size(),
                                                   rt, &options));
        MNNTEST_ASSERT(module != nullptr);
        auto outputs = module->onForward({x});
        MNNTEST_ASSERT(outputs.size() == 6 && outputs.back()->readMap<int>() != nullptr);
        MNNTEST_ASSERT(fused == 1 && separate == 0);
        for (int i = 0; i < 5; ++i) {
            MNNTEST_ASSERT(checkOut(outputs[i], reference[i], seq, ic, "parallel"));
        }
        return true;
    }
};
MNNTestSuiteRegister(ParallelProjectionTest, "op/fused_parallel_projection");

class FusedQKVTest : public MNNTestCase {
public:
    virtual ~FusedQKVTest() = default;
    virtual bool run(int precision) {
        const int seq = 3, ic = 8;
        const int ocs[3] = {8, 4, 4};
        std::vector<float> xData(seq * ic);
        for (int i = 0; i < seq * ic; ++i) {
            xData[i] = (float)((i % 13) - 6) * 0.11f;
        }
        auto x = _Input({seq, ic, 1, 1}, NC4HW4);
        auto xC4 = packC4(xData, seq, ic);
        ::memcpy(x->writeMap<float>(), xC4.data(), xC4.size() * sizeof(float));
        x->unMap();

        std::unique_ptr<OpT> op(new OpT);
        op->type = OpType_FusedLinear;
        op->main.type = OpParameter_FusedLinearParam;
        op->main.value = new FusedLinearParamT;
        op->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
        auto param = op->main.AsFusedLinearParam();
        for (int m = 0; m < 3; ++m) {
            param->convs.push_back(makeConv(ic, ocs[m], m + 1));
        }
        auto expr = Expr::create(std::move(op), {x}, 3);
        // Reference computed from the same weights.
        auto& convs = op->main.AsFusedLinearParam()->convs;
        bool ok = true;
        for (int m = 0; m < 3; ++m) {
            std::vector<float> expected;
            convRef(xData, convs[m]->weight, convs[m]->bias, expected, seq, ic, ocs[m]);
            ok = ok && checkOut(Variable::create(expr, m), expected, seq, ocs[m], "qkv");
        }
        return ok;
    }
};
MNNTestSuiteRegister(FusedQKVTest, "op/fused_qkv");

// 2 members without act_silu_mul: a gate/up projection whose SiLU-mul tail was
// materialized as plain ops, which the split-LoRA patcher produces to inject
// LoRA between the GEMMs and the activation.
class FusedGateUpSplitTest : public MNNTestCase {
public:
    virtual ~FusedGateUpSplitTest() = default;
    virtual bool run(int precision) {
        const int seq = 3, ic = 8;
        const int ocs[2] = {12, 8};
        std::vector<float> xData(seq * ic);
        for (int i = 0; i < seq * ic; ++i) {
            xData[i] = (float)((i % 13) - 6) * 0.11f;
        }
        auto x = _Input({seq, ic, 1, 1}, NC4HW4);
        auto xC4 = packC4(xData, seq, ic);
        ::memcpy(x->writeMap<float>(), xC4.data(), xC4.size() * sizeof(float));
        x->unMap();

        std::unique_ptr<OpT> op(new OpT);
        op->type = OpType_FusedLinear;
        op->main.type = OpParameter_FusedLinearParam;
        op->main.value = new FusedLinearParamT;
        op->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
        auto param = op->main.AsFusedLinearParam();
        for (int m = 0; m < 2; ++m) {
            param->convs.push_back(makeConv(ic, ocs[m], m + 1));
        }
        auto expr = Expr::create(std::move(op), {x}, 2);
        auto& convs = op->main.AsFusedLinearParam()->convs;
        bool ok = true;
        for (int m = 0; m < 2; ++m) {
            std::vector<float> expected;
            convRef(xData, convs[m]->weight, convs[m]->bias, expected, seq, ic, ocs[m]);
            ok = ok && checkOut(Variable::create(expr, m), expected, seq, ocs[m], "gateup_split");
        }
        return ok;
    }
};
MNNTestSuiteRegister(FusedGateUpSplitTest, "op/fused_gateup_split");

// MoE shared expert: out = sigmoid(gate(x)) * (x * down^T + b), the gate value being
// one scalar per token. Metal folds that row multiply into the projection's decode
// GEMV epilogue and, on the routes without the fold (the prefill tiles), runs a
// standalone scaling pass instead -- both must give the reference result.
static bool runRowMulCase(int seq, int ic, int oc) {
    std::vector<float> xData(seq * ic);
    for (int i = 0; i < seq * ic; ++i) {
        xData[i] = (float)((i % 13) - 6) * 0.11f;
    }
    std::vector<float> sData(seq);
    for (int t = 0; t < seq; ++t) {
        sData[t] = 0.25f + 0.05f * (float)(t % 7);
    }
    auto x = _Input({seq, ic, 1, 1}, NC4HW4);
    auto xC4 = packC4(xData, seq, ic);
    ::memcpy(x->writeMap<float>(), xC4.data(), xC4.size() * sizeof(float));
    x->unMap();
    // Single-channel C4 scale: one ftype4 per token, value in component 0.
    auto s = _Input({seq, 1, 1, 1}, NC4HW4);
    auto sC4 = packC4(sData, seq, 1);
    ::memcpy(s->writeMap<float>(), sC4.data(), sC4.size() * sizeof(float));
    s->unMap();

    std::unique_ptr<OpT> op(new OpT);
    op->type = OpType_FusedLinear;
    op->main.type = OpParameter_FusedLinearParam;
    op->main.value = new FusedLinearParamT;
    op->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
    auto param = op->main.AsFusedLinearParam();
    param->convs.push_back(makeConv(ic, oc, seq));
    param->row_mul = true;
    auto expr = Expr::create(std::move(op), {x, s}, 1);
    if (nullptr == expr) {
        return false;
    }
    auto& conv = op->main.AsFusedLinearParam()->convs[0];
    std::vector<float> expected;
    convRef(xData, conv->weight, conv->bias, expected, seq, ic, oc);
    for (int t = 0; t < seq; ++t) {
        for (int o = 0; o < oc; ++o) {
            expected[t * oc + o] *= sData[t];
        }
    }
    char tag[32];
    ::snprintf(tag, sizeof(tag), "row_mul_%d", seq);
    return checkOut(Variable::create(expr, 0), expected, seq, oc, tag);
}

class FusedRowMulTest : public MNNTestCase {
public:
    virtual ~FusedRowMulTest() = default;
    virtual bool run(int precision) {
        bool ok = true;
        ok = runRowMulCase(1, 128, 32) && ok; // eligible for floating-point Metal GEMV
        ok = runRowMulCase(5, 128, 32) && ok; // distinct per-token scales in GEMV
        ok = runRowMulCase(33, 16, 24) && ok; // shape that does not take the GEMV fold
        ok = runRowMulCase(4, 8, 6) && ok;     // output channel needs C4 padding
        return ok;
    }
};
MNNTestSuiteRegister(FusedRowMulTest, "op/fused_row_mul");

static std::vector<int8_t> makeSharedFusedProjModel(int seed) {
    const int ic = 8;
    auto x = _Input({2, ic, 1, 1}, NC4HW4);
    x->setName("x");
    std::unique_ptr<OpT> op(new OpT);
    op->type = OpType_FusedLinear;
    op->name = "shared_fused_proj";
    op->main.type = OpParameter_FusedLinearParam;
    op->main.value = new FusedLinearParamT;
    op->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
    auto param = op->main.AsFusedLinearParam();
    param->convs.push_back(makeConv(ic, 8, seed));
    param->convs.push_back(makeConv(ic, 4, seed + 1));
    auto expr = Expr::create(std::move(op), {x}, 2);
    auto y0 = Variable::create(expr, 0);
    auto y1 = Variable::create(expr, 1);
    y0->setName("y0");
    y1->setName("y1");
    return Variable::save({y0, y1});
}

class FusedProjCPUBaseCloneTest : public MNNTestCase {
public:
    virtual bool run(int precision) {
        auto baseBuffer = makeSharedFusedProjModel(1);
        auto adapterBuffer = makeSharedFusedProjModel(101);
        BackendConfig backendConfig;
        backendConfig.precision = static_cast<BackendConfig::PrecisionMode>(precision);
        backendConfig.memory = static_cast<BackendConfig::MemoryMode>(MNNTestSuite::get()->pStaus.memory);
        ScheduleConfig scheduleConfig;
        scheduleConfig.type = MNN_FORWARD_CPU;
        scheduleConfig.backendConfig = &backendConfig;
        scheduleConfig.numThread = 1;
        std::shared_ptr<Executor::RuntimeManager> runtime(
            Executor::RuntimeManager::createRuntimeManager(scheduleConfig), Executor::RuntimeManager::destroy);
        Module::Config baseConfig;
        baseConfig.rearrange = true;
        std::shared_ptr<Module> base(Module::load({"x"}, {"y0", "y1"}, (const uint8_t*)baseBuffer.data(),
                                                  baseBuffer.size(), runtime, &baseConfig));
        if (!base) {
            return false;
        }
        Module::Config adapterConfig;
        adapterConfig.rearrange = true;
        adapterConfig.base = base.get();
        std::shared_ptr<Module> adapter(Module::load({"x"}, {"y0", "y1"}, (const uint8_t*)adapterBuffer.data(),
                                                     adapterBuffer.size(), runtime, &adapterConfig));
        if (!adapter) {
            return false;
        }
        const int seq = 2, ic = 8;
        std::vector<float> xData(seq * ic);
        for (int i = 0; i < seq * ic; ++i) {
            xData[i] = (float)((i % 9) - 4) * 0.17f;
        }
        auto x = _Input({seq, ic, 1, 1}, NC4HW4);
        auto xC4 = packC4(xData, seq, ic);
        ::memcpy(x->writeMap<float>(), xC4.data(), xC4.size() * sizeof(float));
        x->unMap();
        auto outputs = adapter->onForward({x});
        if (outputs.size() != 2) {
            return false;
        }
        const int ocs[2] = {8, 4};
        bool ok = true;
        for (int m = 0; m < 2; ++m) {
            auto conv = makeConv(ic, ocs[m], m + 1);
            std::vector<float> expected;
            convRef(xData, conv->weight, conv->bias, expected, seq, ic, ocs[m]);
            ok = ok && checkOut(outputs[m], expected, seq, ocs[m], "cpu_base_clone");
        }
        return ok;
    }
};
MNNTestSuiteRegister(FusedProjCPUBaseCloneTest, "op/fused_proj_cpu_base_clone");

// Dense gate/up (CPUIndexedLinear) base shared by a split-LoRA unfold: the
// adapter keeps the same two convs but clears act_silu_mul and reads raw
// gate/up on two outputs. The clone must share the packed bank and emit the
// raw projections, not fold SwiGLU into the gate slot.
static std::vector<int8_t> makeDenseGateUpModel(int seed, bool fused) {
    const int ic = 128;
    auto x = _Input({2, ic, 1, 1}, NC4HW4);
    x->setName("x");
    std::unique_ptr<OpT> op(new OpT);
    op->type = OpType_FusedLinear;
    op->name = "dense_gateup";
    op->main.type = OpParameter_FusedLinearParam;
    op->main.value = new FusedLinearParamT;
    op->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
    auto param = op->main.AsFusedLinearParam();
    param->act_silu_mul = fused;
    param->convs.push_back(makeConv(ic, 64, seed));
    param->convs.push_back(makeConv(ic, 64, seed + 1));
    auto expr = Expr::create(std::move(op), {x}, fused ? 1 : 2);
    auto y0 = Variable::create(expr, 0);
    y0->setName("y0");
    if (fused) {
        return Variable::save({y0});
    }
    auto y1 = Variable::create(expr, 1);
    y1->setName("y1");
    return Variable::save({y0, y1});
}

class FusedDenseGateUpRawCloneTest : public MNNTestCase {
public:
    virtual bool run(int precision) {
        const int ic = 128, oc = 64;
        auto baseBuffer = makeDenseGateUpModel(1, true);
        auto adapterBuffer = makeDenseGateUpModel(1, false);
        BackendConfig backendConfig;
        backendConfig.precision = static_cast<BackendConfig::PrecisionMode>(precision);
        backendConfig.memory = BackendConfig::Memory_Low;
        ScheduleConfig scheduleConfig;
        scheduleConfig.type = MNN_FORWARD_CPU;
        scheduleConfig.backendConfig = &backendConfig;
        scheduleConfig.numThread = 1;
        std::shared_ptr<Executor::RuntimeManager> runtime(
            Executor::RuntimeManager::createRuntimeManager(scheduleConfig), Executor::RuntimeManager::destroy);
        Module::Config baseConfig;
        baseConfig.rearrange = true;
        std::shared_ptr<Module> base(Module::load({"x"}, {"y0"}, (const uint8_t*)baseBuffer.data(),
                                                  baseBuffer.size(), runtime, &baseConfig));
        if (!base) {
            return false;
        }
        Module::Config adapterConfig;
        adapterConfig.rearrange = true;
        adapterConfig.base = base.get();
        std::shared_ptr<Module> adapter(Module::load({"x"}, {"y0", "y1"}, (const uint8_t*)adapterBuffer.data(),
                                                     adapterBuffer.size(), runtime, &adapterConfig));
        if (!adapter) {
            return false;
        }
        auto gateConv = makeConv(ic, oc, 1);
        auto upConv = makeConv(ic, oc, 2);
        bool ok = true;
        for (int seq : {1, 5}) {
            std::vector<float> xData(seq * ic);
            for (int i = 0; i < seq * ic; ++i) {
                xData[i] = (float)((i % 11) - 5) * 0.13f;
            }
            auto x = _Input({seq, ic, 1, 1}, NC4HW4);
            auto xC4 = packC4(xData, seq, ic);
            ::memcpy(x->writeMap<float>(), xC4.data(), xC4.size() * sizeof(float));
            x->unMap();
            auto outputs = adapter->onForward({x});
            if (outputs.size() != 2) {
                return false;
            }
            std::vector<float> gate, up;
            convRef(xData, gateConv->weight, gateConv->bias, gate, seq, ic, oc);
            convRef(xData, upConv->weight, upConv->bias, up, seq, ic, oc);
            ok = ok && checkOut(outputs[0], gate, seq, oc, "dense_raw_gate");
            ok = ok && checkOut(outputs[1], up, seq, oc, "dense_raw_up");
        }
        return ok;
    }
};
MNNTestSuiteRegister(FusedDenseGateUpRawCloneTest, "op/fused_dense_gateup_raw_clone");

// Folded LN with external gamma/beta under a reused mmap weight cache: the
// cache hit creates from the original op (gamma empty) and rearrange clones
// the composite onto the repacked op. A lazy LN must initialize its own buffers.
class FusedProjMmapLNTest : public MNNTestCase {
protected:
    bool runFusedProjMmapLN(int precision, MNNForwardType forwardType, const char* tag) {
        const int seq = 2, ic = 8;
        const int ocs[2] = {8, 4};
        const float eps = 1e-5f;
        const bool openCL = forwardType == MNN_FORWARD_OPENCL;
        std::vector<float> gamma(ic), beta(ic, 0.0f);
        for (int c = 0; c < ic; ++c) {
            gamma[c] = 0.85f + 0.04f * c;
        }
        const bool metal = forwardType == MNN_FORWARD_METAL;
        std::string dir = metal ? "fused_proj_metal_mmap_cache" :
                          openCL ? "fused_proj_opencl_mmap_cache" : "fused_proj_cpu_mmap_cache";
#if defined(__ENVIRONMENT_IPHONE_OS_VERSION_MIN_REQUIRED__)
        // An iOS app's working directory may be read-only.
        if (metal && std::getenv("HOME")) {
            dir = MNNFilePathConcat(std::getenv("HOME"), "Documents/" + dir);
        }
#endif
        const std::string weightFile = MNNFilePathConcat(dir, "ln.weight");
        if (!MNNDirExist(dir.c_str()) && !MNNCreateDir(dir.c_str())) {
            return false;
        }
        auto pStatus = MNNTestSuite::get()->pStaus;
        std::string prefix = openCL ? "1_0_0_0_" : "0_0_0_0_";
        const std::string postfix = metal ? "metal.weight" : openCL ? "opencl.weight" : "static";
        if (metal) {
#if MNN_METAL_ENABLED
            bool rawFp8 = false;
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
            rawFp8 = MetalFp8::deviceSupported();
#endif
            prefix = metalWeightCachePrefix(precision != BackendConfig::Precision_High, pStatus.memory, rawFp8);
#else
            return false;
#endif
        } else if (!openCL) {
            prefix[2] += precision;
            prefix[4] += pStatus.memory;
            prefix[6] += pStatus.power;
        }
        const std::string syncFile = MNNFilePathConcat(dir, prefix + "sync." + postfix);
        auto cleanup = [&]() {
            for (int i = 0; i < 4; ++i) {
                auto name = MNNFilePathConcat(dir, prefix + std::to_string(i) + "." + postfix);
                if (MNNFileExist(name.c_str())) {
                    MNNRemoveFile(name.c_str());
                }
            }
            if (MNNFileExist(syncFile.c_str())) {
                MNNRemoveFile(syncFile.c_str());
            }
            if (MNNFileExist(weightFile.c_str())) {
                MNNRemoveFile(weightFile.c_str());
            }
        };
        cleanup();
        {
            FILE* f = fopen(weightFile.c_str(), "wb");
            if (f == nullptr) {
                return false;
            }
            fwrite(gamma.data(), sizeof(float), ic, f);
            fwrite(beta.data(), sizeof(float), ic, f);
            fclose(f);
        }

        std::vector<int8_t> model;
        {
            auto residual = _Input({seq, ic, 1, 1}, NC4HW4);
            residual->setName("residual");
            auto hidden = _Input({seq, ic, 1, 1}, NC4HW4);
            hidden->setName("hidden");
            std::unique_ptr<OpT> op(new OpT);
            op->type = OpType_FusedLinear;
            op->name = "fused_proj_ln";
            op->main.type = OpParameter_FusedLinearParam;
            op->main.value = new FusedLinearParamT;
            op->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
            auto param = op->main.AsFusedLinearParam();
            param->has_ln = true;
            param->ln.reset(new LayerNormT);
            param->ln->epsilon = eps;
            param->ln->axis = {-1};
            param->ln->useRMSNorm = true;
            param->ln->external = {0, (int64_t)(ic * sizeof(float)), (int64_t)(ic * sizeof(float))};
            for (int m = 0; m < 2; ++m) {
                param->convs.push_back(makeConv(ic, ocs[m], m + 1));
            }
            auto expr = Expr::create(std::move(op), {residual, hidden}, 3);
            std::vector<VARP> outs;
            for (int i = 0; i < 3; ++i) {
                outs.emplace_back(Variable::create(expr, i));
                outs.back()->setName("y" + std::to_string(i));
            }
            model = Variable::save(outs);
        }

        std::vector<float> resData(seq * ic), hidData(seq * ic);
        for (int i = 0; i < seq * ic; ++i) {
            resData[i] = (float)((i % 7) - 3) * 0.19f;
            hidData[i] = (float)((i % 9) - 4) * -0.07f;
        }
        std::vector<float> d(seq * ic), norm(seq * ic);
        for (int t = 0; t < seq; ++t) {
            float ss = 0.0f;
            for (int c = 0; c < ic; ++c) {
                d[t * ic + c] = resData[t * ic + c] + hidData[t * ic + c];
                ss += d[t * ic + c] * d[t * ic + c];
            }
            float inv = 1.0f / sqrtf(ss / ic + eps);
            for (int c = 0; c < ic; ++c) {
                norm[t * ic + c] = d[t * ic + c] * inv * gamma[c];
            }
        }

        // Create the cache, rebuild with only the sync marker missing, then reuse it.
        bool ok = true;
        for (int phase = 0; phase < 3 && ok; ++phase) {
            if (phase == 1 && MNNRemoveFile(syncFile.c_str()) != NO_ERROR) {
                ok = false;
                break;
            }
            BackendConfig backendConfig;
            backendConfig.precision = static_cast<BackendConfig::PrecisionMode>(precision);
            backendConfig.memory = static_cast<BackendConfig::MemoryMode>(pStatus.memory);
            backendConfig.power = static_cast<BackendConfig::PowerMode>(pStatus.power);
            const int runtimeMode = openCL ? MNN_GPU_MEMORY_BUFFER | MNN_GPU_TUNING_NONE : 1;
            ScheduleConfig scheduleConfig;
            scheduleConfig.type = forwardType;
            scheduleConfig.backendConfig = &backendConfig;
            scheduleConfig.numThread = runtimeMode;
            auto executor = Executor::newExecutor(forwardType, backendConfig, runtimeMode);
            if (!executor) {
                ok = false;
                break;
            }
            ExecutorScope scope(executor);
            std::shared_ptr<Executor::RuntimeManager> runtime(
                Executor::RuntimeManager::createRuntimeManager(scheduleConfig), Executor::RuntimeManager::destroy);
            runtime->setHint(Interpreter::USE_CACHED_MMAP, 1);
            runtime->setExternalPath(dir, Interpreter::EXTERNAL_WEIGHT_DIR);
            runtime->setExternalFile(weightFile);
            Module::Config config;
            config.rearrange = true;
            std::shared_ptr<Module> module(Module::load({"residual", "hidden"}, {"y0", "y1", "y2"},
                                                        (const uint8_t*)model.data(), model.size(), runtime, &config),
                                           Module::destroy);
            if (!module) {
                ok = false;
                break;
            }
            auto runtimes = Executor::getRuntime();
            auto it = runtimes.first.find(forwardType);
            if (it == runtimes.first.end() || it->second->hint().useCachedMmap != (phase == 2 ? 2 : 1)) {
                MNN_ERROR("FusedProj %s: unexpected mmap state after load in phase %d\n", tag, phase);
                ok = false;
                break;
            }
            auto residual = _Input({seq, ic, 1, 1}, NC4HW4);
            auto hidden = _Input({seq, ic, 1, 1}, NC4HW4);
            auto resC4 = packC4(resData, seq, ic);
            auto hidC4 = packC4(hidData, seq, ic);
            ::memcpy(residual->writeMap<float>(), resC4.data(), resC4.size() * sizeof(float));
            ::memcpy(hidden->writeMap<float>(), hidC4.data(), hidC4.size() * sizeof(float));
            residual->unMap();
            hidden->unMap();
            auto outputs = module->onForward({residual, hidden});
            if (outputs.size() != 3) {
                ok = false;
                break;
            }
            for (int m = 0; m < 2; ++m) {
                auto conv = makeConv(ic, ocs[m], m + 1);
                std::vector<float> expected;
                convRef(norm, conv->weight, conv->bias, expected, seq, ic, ocs[m]);
                ok = ok && checkOut(outputs[m], expected, seq, ocs[m], tag);
            }
            ok = ok && checkOut(outputs[2], d, seq, ic, tag);
            // After resize the mmap pool is sealed. Later executions must load
            // their own parameters while persistent caching remains enabled.
            if (it->second->hint().useCachedMmap != 1) {
                MNN_ERROR("FusedProj %s: unexpected mmap state after resize in phase %d\n", tag, phase);
                ok = false;
            }
            if (!ok) {
                MNN_ERROR("FusedProj %s: phase %d failed\n", tag, phase);
            }
            if (!MNNFileExist(syncFile.c_str())) {
                MNN_ERROR("FusedProj %s: weight cache was not written\n", tag);
                ok = false;
            }
        }
        cleanup();
        return ok;
    }
};

class FusedProjCPUMmapLNTest : public FusedProjMmapLNTest {
public:
    virtual bool run(int precision) { return runFusedProjMmapLN(precision, MNN_FORWARD_CPU, "cpu_mmap_ln"); }
};
MNNTestSuiteRegister(FusedProjCPUMmapLNTest, "op/fused_proj_cpu_mmap_ln");

class FusedProjOpenCLMmapLNTest : public FusedProjMmapLNTest {
public:
    virtual bool run(int precision) {
        if (MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_OPENCL) {
            return true;
        }
        return runFusedProjMmapLN(precision, MNN_FORWARD_OPENCL, "opencl_mmap_ln");
    }
};
MNNTestSuiteRegister(FusedProjOpenCLMmapLNTest, "op/fused_proj_opencl_mmap_ln");

class FusedProjMetalMmapLNTest : public FusedProjMmapLNTest {
public:
    bool run(int precision) override {
        if (MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_METAL) {
            return true;
        }
        return runFusedProjMmapLN(precision, MNN_FORWARD_METAL, "metal_mmap_ln");
    }
};
MNNTestSuiteRegister(FusedProjMetalMmapLNTest, "op/fused_proj_metal_mmap_ln");

class FusedGateUpTest : public MNNTestCase {
public:
    virtual ~FusedGateUpTest() = default;
    virtual bool run(int precision) {
        const int seq = 2, ic = 8, oc = 8;
        std::vector<float> xData(seq * ic);
        for (int i = 0; i < seq * ic; ++i) {
            xData[i] = (float)((i % 11) - 5) * 0.13f;
        }
        auto x = _Input({seq, ic, 1, 1}, NC4HW4);
        auto xC4 = packC4(xData, seq, ic);
        ::memcpy(x->writeMap<float>(), xC4.data(), xC4.size() * sizeof(float));
        x->unMap();

        std::unique_ptr<OpT> op(new OpT);
        op->type = OpType_FusedLinear;
        op->main.type = OpParameter_FusedLinearParam;
        op->main.value = new FusedLinearParamT;
        op->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
        auto param = op->main.AsFusedLinearParam();
        param->act_silu_mul = true;
        param->convs.push_back(makeConv(ic, oc, 1)); // gate
        param->convs.push_back(makeConv(ic, oc, 2)); // up
        auto expr = Expr::create(std::move(op), {x}, 1);

        auto& convs = op->main.AsFusedLinearParam()->convs;
        std::vector<float> gate, up;
        convRef(xData, convs[0]->weight, convs[0]->bias, gate, seq, ic, oc);
        convRef(xData, convs[1]->weight, convs[1]->bias, up, seq, ic, oc);
        std::vector<float> expected(seq * oc);
        for (int i = 0; i < seq * oc; ++i) {
            expected[i] = up[i] * (gate[i] / (1.0f + expf(-gate[i])));
        }
        return checkOut(Variable::create(expr, 0), expected, seq, oc, "gateup");
    }
};
MNNTestSuiteRegister(FusedGateUpTest, "op/fused_gateup");

// gate/up MLP with the block-input RMSNorm folded in: in [residual, hidden],
// out [silu_mul, residual_out]. seq == 1 is the decode shape, the only one a
// backend's fused GEMV path can take.
class FusedGateUpLNTest : public MNNTestCase {
public:
    FusedGateUpLNTest(int seq) : mSeq(seq) {
    }
    virtual ~FusedGateUpLNTest() = default;
    virtual bool run(int precision) {
        const int seq = mSeq, ic = 8, oc = 8;
        const float eps = 1e-5f;
        std::vector<float> resData(seq * ic), hidData(seq * ic), gamma(ic);
        for (int i = 0; i < seq * ic; ++i) {
            resData[i] = (float)((i % 7) - 3) * 0.17f;
            hidData[i] = (float)((i % 5) - 2) * -0.11f;
        }
        for (int c = 0; c < ic; ++c) {
            gamma[c] = 0.9f + 0.03f * c;
        }
        auto residual = _Input({seq, ic, 1, 1}, NC4HW4);
        auto hidden   = _Input({seq, ic, 1, 1}, NC4HW4);
        auto resC4 = packC4(resData, seq, ic);
        auto hidC4 = packC4(hidData, seq, ic);
        ::memcpy(residual->writeMap<float>(), resC4.data(), resC4.size() * sizeof(float));
        ::memcpy(hidden->writeMap<float>(), hidC4.data(), hidC4.size() * sizeof(float));
        residual->unMap();
        hidden->unMap();

        std::unique_ptr<OpT> op(new OpT);
        op->type = OpType_FusedLinear;
        op->main.type = OpParameter_FusedLinearParam;
        op->main.value = new FusedLinearParamT;
        op->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
        auto param = op->main.AsFusedLinearParam();
        param->act_silu_mul = true;
        param->has_ln = true;
        param->ln.reset(new LayerNormT);
        param->ln->epsilon = eps;
        param->ln->gamma = gamma;
        param->ln->beta = std::vector<float>(ic, 0.0f);
        param->ln->axis = {-1};
        param->ln->useRMSNorm = true;
        param->convs.push_back(makeConv(ic, oc, 1)); // gate
        param->convs.push_back(makeConv(ic, oc, 2)); // up
        auto expr = Expr::create(std::move(op), {residual, hidden}, 2);

        std::vector<float> d(seq * ic), norm(seq * ic);
        for (int t = 0; t < seq; ++t) {
            float ss = 0.0f;
            for (int c = 0; c < ic; ++c) {
                d[t * ic + c] = resData[t * ic + c] + hidData[t * ic + c];
                ss += d[t * ic + c] * d[t * ic + c];
            }
            float inv = 1.0f / sqrtf(ss / ic + eps);
            for (int c = 0; c < ic; ++c) {
                norm[t * ic + c] = d[t * ic + c] * inv * gamma[c];
            }
        }
        auto& convs = op->main.AsFusedLinearParam()->convs;
        std::vector<float> gate, up;
        convRef(norm, convs[0]->weight, convs[0]->bias, gate, seq, ic, oc);
        convRef(norm, convs[1]->weight, convs[1]->bias, up, seq, ic, oc);
        std::vector<float> expected(seq * oc);
        for (int i = 0; i < seq * oc; ++i) {
            expected[i] = up[i] * (gate[i] / (1.0f + expf(-gate[i])));
        }
        bool ok = checkOut(Variable::create(expr, 0), expected, seq, oc, "gateup_ln_proj");
        ok = ok && checkOut(Variable::create(expr, 1), d, seq, ic, "gateup_ln_residual");
        return ok;
    }

private:
    int mSeq;
};
class FusedGateUpLNPrefillTest : public FusedGateUpLNTest {
public:
    FusedGateUpLNPrefillTest() : FusedGateUpLNTest(2) {
    }
};
class FusedGateUpLNDecodeTest : public FusedGateUpLNTest {
public:
    FusedGateUpLNDecodeTest() : FusedGateUpLNTest(1) {
    }
};
MNNTestSuiteRegister(FusedGateUpLNPrefillTest, "op/fused_gateup_ln");
MNNTestSuiteRegister(FusedGateUpLNDecodeTest, "op/fused_gateup_ln_decode");

class FusedQKVLNTest : public MNNTestCase {
public:
    virtual ~FusedQKVLNTest() = default;
    virtual bool run(int precision) {
        const int seq = 2, ic = 8;
        const int ocs[3] = {8, 4, 4};
        const float eps = 1e-5f;
        std::vector<float> resData(seq * ic), hidData(seq * ic), gamma(ic);
        for (int i = 0; i < seq * ic; ++i) {
            resData[i] = (float)((i % 7) - 3) * 0.19f;
            hidData[i] = (float)((i % 9) - 4) * -0.07f;
        }
        for (int c = 0; c < ic; ++c) {
            gamma[c] = 0.8f + 0.05f * c;
        }
        auto residual = _Input({seq, ic, 1, 1}, NC4HW4);
        auto hidden   = _Input({seq, ic, 1, 1}, NC4HW4);
        auto resC4 = packC4(resData, seq, ic);
        auto hidC4 = packC4(hidData, seq, ic);
        ::memcpy(residual->writeMap<float>(), resC4.data(), resC4.size() * sizeof(float));
        ::memcpy(hidden->writeMap<float>(), hidC4.data(), hidC4.size() * sizeof(float));
        residual->unMap();
        hidden->unMap();

        std::unique_ptr<OpT> op(new OpT);
        op->type = OpType_FusedLinear;
        op->main.type = OpParameter_FusedLinearParam;
        op->main.value = new FusedLinearParamT;
        op->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
        auto param = op->main.AsFusedLinearParam();
        param->has_ln = true;
        param->ln.reset(new LayerNormT);
        param->ln->epsilon = eps;
        param->ln->gamma = gamma;
        param->ln->beta = std::vector<float>(ic, 0.0f);
        param->ln->axis = {-1};
        param->ln->useRMSNorm = true;
        for (int m = 0; m < 3; ++m) {
            param->convs.push_back(makeConv(ic, ocs[m], m + 1));
        }
        // in [residual, hidden], out [q, k, v, residual_out]
        auto expr = Expr::create(std::move(op), {residual, hidden}, 4);

        // Reference: d = residual + hidden; n = rmsnorm(d) * gamma; residual_out = d.
        std::vector<float> d(seq * ic), norm(seq * ic);
        for (int t = 0; t < seq; ++t) {
            float ss = 0.0f;
            for (int c = 0; c < ic; ++c) {
                d[t * ic + c] = resData[t * ic + c] + hidData[t * ic + c];
                ss += d[t * ic + c] * d[t * ic + c];
            }
            float inv = 1.0f / sqrtf(ss / ic + eps);
            for (int c = 0; c < ic; ++c) {
                norm[t * ic + c] = d[t * ic + c] * inv * gamma[c];
            }
        }
        bool ok = checkOut(Variable::create(expr, 3), d, seq, ic, "qkv_ln_residual");
        auto& convs = op->main.AsFusedLinearParam()->convs;
        for (int m = 0; m < 3; ++m) {
            std::vector<float> expected;
            convRef(norm, convs[m]->weight, convs[m]->bias, expected, seq, ic, ocs[m]);
            ok = ok && checkOut(Variable::create(expr, m), expected, seq, ocs[m], "qkv_ln_proj");
        }
        return ok;
    }
};
MNNTestSuiteRegister(FusedQKVLNTest, "op/fused_qkv_ln");

// Qwen3.5 linear attention exports four shared-input projections
// (in_proj_qkv/z/b/a) as one FusedLinear, with the block-input RMSNorm folded in.
class FusedQKVP4LNTest : public MNNTestCase {
public:
    virtual ~FusedQKVP4LNTest() = default;
    virtual bool run(int precision) {
        const int seq = 2, ic = 8;
        const int ocs[4] = {12, 8, 4, 4};
        const float eps = 1e-5f;
        std::vector<float> resData(seq * ic), hidData(seq * ic), gamma(ic);
        for (int i = 0; i < seq * ic; ++i) {
            resData[i] = (float)((i % 5) - 2) * 0.23f;
            hidData[i] = (float)((i % 11) - 5) * -0.09f;
        }
        for (int c = 0; c < ic; ++c) {
            gamma[c] = 1.1f - 0.04f * c;
        }
        auto residual = _Input({seq, ic, 1, 1}, NC4HW4);
        auto hidden   = _Input({seq, ic, 1, 1}, NC4HW4);
        auto resC4 = packC4(resData, seq, ic);
        auto hidC4 = packC4(hidData, seq, ic);
        ::memcpy(residual->writeMap<float>(), resC4.data(), resC4.size() * sizeof(float));
        ::memcpy(hidden->writeMap<float>(), hidC4.data(), hidC4.size() * sizeof(float));
        residual->unMap();
        hidden->unMap();

        std::unique_ptr<OpT> op(new OpT);
        op->type = OpType_FusedLinear;
        op->main.type = OpParameter_FusedLinearParam;
        op->main.value = new FusedLinearParamT;
        op->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
        auto param = op->main.AsFusedLinearParam();
        param->has_ln = true;
        param->ln.reset(new LayerNormT);
        param->ln->epsilon = eps;
        param->ln->gamma = gamma;
        param->ln->beta = std::vector<float>(ic, 0.0f);
        param->ln->axis = {-1};
        param->ln->useRMSNorm = true;
        for (int m = 0; m < 4; ++m) {
            param->convs.push_back(makeConv(ic, ocs[m], m + 1));
        }
        // in [residual, hidden], out [qkv, z, b, a, residual_out]
        auto expr = Expr::create(std::move(op), {residual, hidden}, 5);

        std::vector<float> d(seq * ic), norm(seq * ic);
        for (int t = 0; t < seq; ++t) {
            float ss = 0.0f;
            for (int c = 0; c < ic; ++c) {
                d[t * ic + c] = resData[t * ic + c] + hidData[t * ic + c];
                ss += d[t * ic + c] * d[t * ic + c];
            }
            float inv = 1.0f / sqrtf(ss / ic + eps);
            for (int c = 0; c < ic; ++c) {
                norm[t * ic + c] = d[t * ic + c] * inv * gamma[c];
            }
        }
        bool ok = checkOut(Variable::create(expr, 4), d, seq, ic, "qkv_p4_ln_residual");
        auto& convs = op->main.AsFusedLinearParam()->convs;
        for (int m = 0; m < 4; ++m) {
            std::vector<float> expected;
            convRef(norm, convs[m]->weight, convs[m]->bias, expected, seq, ic, ocs[m]);
            ok = ok && checkOut(Variable::create(expr, m), expected, seq, ocs[m], "qkv_p4_ln_proj");
        }
        return ok;
    }
};
MNNTestSuiteRegister(FusedQKVP4LNTest, "op/fused_qkv_p4_ln");

// --- Quantized decode-shape coverage -----------------------------------------
//
// The float cases above never reach a backend's fused GEMV path: Metal's
// mDecodeFusionEligible is only set for quantized convs under Memory_Low. These cases
// run at seq == 1 with 4/8-bit weights under their own Memory_Low executor to
// exercise the Metal FusedLinear group GEMV and its optional LN fold.
// The mixed-bit case makes the projection fusion fail on purpose (quant layout
// mismatch): the LayerNorm must then stay a separate dispatch — the regression
// guard for MetalFusedProj::setupFusion ignoring the projection-fusion result.

#include <MNN/expr/Executor.hpp>
#include "core/IDSTEncoder.hpp"

// Asymmetric block quant, mirroring _HybridConv: alpha carries (min, scale)
// pairs; recon receives the dequantized weights for the fp32 reference.
static std::unique_ptr<Convolution2DT> makeQuantConv(int ic, int oc, int nbits, int blocksize, int seed,
                                                     std::vector<float>& recon, std::vector<float>& bias) {
    const float threshold = (float)(1 << (nbits - 1)) - 1.0f;
    const float clampMin  = -threshold - 1.0f;
    const int blocknum    = ic / blocksize;
    std::vector<float> alpha(2 * oc * blocknum);
    std::vector<int8_t> quantized(oc * ic);
    bias.resize(oc);
    recon.resize(oc * ic);
    for (int o = 0; o < oc; ++o) {
        bias[o] = (float)(((o * 5 + seed * 3) % 11) - 5) * 0.013f;
        for (int i = 0; i < ic; ++i) {
            recon[o * ic + i] = (float)(((o * ic + i) * 7 + seed * 13) % 17 - 8) * 0.021f;
        }
    }
    for (int o = 0; o < oc; ++o) {
        for (int b = 0; b < blocknum; ++b) {
            auto w = recon.data() + o * ic + b * blocksize;
            float mn = w[0], mx = w[0];
            for (int u = 1; u < blocksize; ++u) {
                mn = std::min(mn, w[u]);
                mx = std::max(mx, w[u]);
            }
            const float scale        = (mx - mn) / (threshold - clampMin);
            alpha[2 * (o * blocknum + b)]     = mn;
            alpha[2 * (o * blocknum + b) + 1] = scale;
            for (int u = 0; u < blocksize; ++u) {
                int q = (int)std::round((w[u] - mn) / scale) + (int)clampMin;
                q = std::max((int)clampMin, std::min((int)threshold, q));
                quantized[o * ic + b * blocksize + u] = static_cast<int8_t>(q);
                w[u] = (q - (int)clampMin) * scale + mn;
            }
        }
    }
    std::unique_ptr<Convolution2DT> conv(new Convolution2DT);
    conv->common.reset(new Convolution2DCommonT);
    conv->common->kernelX     = 1;
    conv->common->kernelY     = 1;
    conv->common->inputCount  = ic;
    conv->common->outputCount = oc;
    // Encode the exact codes used by the reference. Fast math can round ties
    // differently when a second quantization pass uses a reciprocal multiply.
    conv->quanParameter = IDSTEncoder::encode(nullptr, alpha, blocksize, oc * blocknum,
                                              /*async=*/true, quantized.data(), (int)clampMin, {nbits, false});
    conv->bias = bias;
    return conv;
}

// Input dynamic quant + fp16 storage make byte-exactness impossible; same
// tolerance shape as QKVFusionTest.
//
// relTol < 0 keeps the legacy compound bound `err > 0.5 && err / maxVal > 0.1`,
// which needs BOTH conditions and therefore tolerates a ~63% relative error at
// maxVal ~ 0.6 -- it once waved through a kernel that dropped whole quant blocks
// (ratio 2.45). Callers covering a path that has never executed should pass an
// explicit relTol instead; 0.05 leaves ~26x headroom over the 0.19% worst ratio
// measured on Metal, while the CPU decode-shape cases sit at 5-6% and are the
// reason the legacy bound is still the default.
static bool checkOutLoose(VARP out, const std::vector<float>& expectedPlain, int seq, int channel,
                          const char* tag, float relTol = -1.0f) {
    auto expectedC4 = packC4(expectedPlain, seq, channel);
    auto info = out->getInfo();
    if (info == nullptr || info->dim.size() != 4 || info->dim[0] != seq || info->dim[1] != channel) {
        MNN_ERROR("FusedProj %s: bad shape\n", tag);
        return false;
    }
    auto ptr = out->readMap<float>();
    if (ptr == nullptr) {
        MNN_ERROR("FusedProj %s: null output\n", tag);
        return false;
    }
    float maxVal = 0.001f;
    for (auto v : expectedC4) {
        maxVal = std::max(maxVal, fabsf(v));
    }
    float maxErr = 0.0f;
    for (size_t i = 0; i < expectedC4.size(); ++i) {
        float err = fabsf(ptr[i] - expectedC4[i]);
        maxErr = std::max(maxErr, err);
        const bool bad = (relTol >= 0.0f)
                             ? (err > std::max(relTol * maxVal, 1e-4f))
                             : (err > 0.5f && err / maxVal > 0.1f);
        if (!std::isfinite(ptr[i]) || !std::isfinite(expectedC4[i]) || bad) {
            MNN_ERROR("FusedProj %s[%d]: got %f, expect %f (maxVal %f, maxErr %f, relTol %f)\n",
                      tag, (int)i, ptr[i], expectedC4[i], maxVal, maxErr, relTol);
            return false;
        }
    }
    return true;
}

// Quantized FusedLinear with folded LN. seq 1 is the decode shape; seq >= 256
// reaches the prefill M64 tile and its gate/up dual epilogue.
// bitsPerConv.size() selects the flavour: 2 = gate/up (act_silu_mul), else qkv.
static bool runQuantLNCase(const std::vector<int>& bitsPerConv, const std::vector<int>& ocs, const char* tag,
                           int seq = 1, int ic = 128, int blocksize = 32, float gammaStep = 0.002f, bool hasLn = true,
                           float relTol = -1.0f, bool useFp8Compute = false, int inferredInputMask = 0) {
    const float eps = 1e-5f;
    const bool gateUp = bitsPerConv.size() == 2;

    auto status = MNNTestSuite::get()->pStaus;
    BackendConfig config;
    config.precision = (BackendConfig::PrecisionMode)status.precision;
    config.memory    = BackendConfig::Memory_Low;
    const int threads = gateUp && status.forwardType == MNN_FORWARD_CPU ? std::max(1, status.thread) : 1;
    auto exe = Executor::newExecutor((MNNForwardType)status.forwardType, config, threads);
    ExecutorScope scope(exe);
    std::shared_ptr<Executor::RuntimeManager> manager;
    if (useFp8Compute) {
        ScheduleConfig schedule;
        schedule.type = (MNNForwardType)status.forwardType;
        schedule.numThread = 1;
        schedule.backendConfig = &config;
        manager.reset(Executor::RuntimeManager::createRuntimeManager(schedule));
        if (!manager)
            return false;
        manager->setHint(Interpreter::FLOAT_COMPUTE_FORMAT, int(FloatFormat::FP8_E4M3));
    }

    std::vector<float> resData(seq * ic), hidData(seq * ic), gamma(ic);
    for (int i = 0; i < seq * ic; ++i) {
        resData[i] = (float)((i % 7) - 3) * 0.17f;
        hidData[i] = (float)((i % 5) - 2) * -0.11f;
    }
    for (int c = 0; c < ic; ++c) {
        gamma[c] = 0.9f + gammaStep * c;
    }
    auto residual = _Input({seq, ic, 1, 1}, NC4HW4);
    auto hidden   = _Input({seq, ic, 1, 1}, NC4HW4);
    auto resC4 = packC4(resData, seq, ic);
    auto hidC4 = packC4(hidData, seq, ic);
    ::memcpy(residual->writeMap<float>(), resC4.data(), resC4.size() * sizeof(float));
    ::memcpy(hidden->writeMap<float>(), hidC4.data(), hidC4.size() * sizeof(float));
    residual->unMap();
    hidden->unMap();

    std::unique_ptr<OpT> op(new OpT);
    op->type = OpType_FusedLinear;
    op->main.type = OpParameter_FusedLinearParam;
    op->main.value = new FusedLinearParamT;
    op->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
    auto param = op->main.AsFusedLinearParam();
    param->act_silu_mul = gateUp;
    param->has_ln = hasLn;
    if (hasLn) {
        param->ln.reset(new LayerNormT);
        param->ln->epsilon = eps;
        param->ln->gamma = gamma;
        param->ln->beta = std::vector<float>(ic, 0.0f);
        param->ln->axis = {-1};
        param->ln->useRMSNorm = true;
    }
    std::vector<std::vector<float>> recon(bitsPerConv.size()), bias(bitsPerConv.size());
    for (size_t m = 0; m < bitsPerConv.size(); ++m) {
        param->convs.push_back(makeQuantConv(ic, ocs[m], bitsPerConv[m], blocksize, (int)m + 1, recon[m], bias[m]));
        if (inferredInputMask & (1 << m)) {
            param->convs.back()->common->inputCount = 0;
        }
    }
    const int numProjOut = gateUp ? 1 : (int)bitsPerConv.size();
    const std::vector<VARP> inputs = hasLn ? std::vector<VARP>{residual, hidden} : std::vector<VARP>{hidden};
    auto expr = Expr::create(std::move(op), inputs, numProjOut + (hasLn ? 1 : 0));
    std::vector<VARP> actual;
    for (int i = 0; i < numProjOut + (hasLn ? 1 : 0); ++i) {
        actual.push_back(Variable::create(expr, i));
    }
    std::shared_ptr<Module> module;
    if (manager) {
        std::vector<std::string> inputNames, outputNames;
        for (int i = 0; i < (int)inputs.size(); ++i) {
            inputNames.push_back("input_" + std::to_string(i));
            inputs[i]->setName(inputNames.back());
        }
        for (int i = 0; i < (int)actual.size(); ++i) {
            outputNames.push_back("output_" + std::to_string(i));
            actual[i]->setName(outputNames.back());
        }
        auto buffer = Variable::save(actual);
        module.reset(Module::load(inputNames, outputNames, (uint8_t*)buffer.data(), buffer.size(), manager));
        if (!module) {
            return false;
        }
        actual = module->onForward(inputs);
    }

    std::vector<float> d(seq * ic), norm(seq * ic);
    for (int t = 0; t < seq; ++t) {
        float ss = 0.0f;
        for (int c = 0; c < ic; ++c) {
            d[t * ic + c] = resData[t * ic + c] + hidData[t * ic + c];
            ss += d[t * ic + c] * d[t * ic + c];
        }
        float inv = 1.0f / sqrtf(ss / ic + eps);
        for (int c = 0; c < ic; ++c) {
            norm[t * ic + c] = d[t * ic + c] * inv * gamma[c];
        }
    }
    bool ok = true;
    if (hasLn) {
        ok = checkOutLoose(actual[numProjOut], d, seq, ic, (std::string(tag) + "_residual").c_str(), relTol);
    } else {
        norm = hidData;
    }
    if (gateUp) {
        std::vector<float> gate, up, expected(seq * ocs[0]);
        convRef(norm, recon[0], bias[0], gate, seq, ic, ocs[0]);
        convRef(norm, recon[1], bias[1], up, seq, ic, ocs[0]);
        for (int i = 0; i < seq * ocs[0]; ++i) {
            expected[i] = up[i] * (gate[i] / (1.0f + expf(-gate[i])));
        }
        ok = ok && checkOutLoose(actual[0], expected, seq, ocs[0], tag, relTol);
    } else {
        for (size_t m = 0; m < bitsPerConv.size(); ++m) {
            std::vector<float> expected;
            convRef(norm, recon[m], bias[m], expected, seq, ic, ocs[m]);
            ok = ok && checkOutLoose(actual[m], expected, seq, ocs[m], tag, relTol);
        }
    }
    if (!ok) {
        MNN_ERROR("FusedProj quant case %s FAILED\n", tag);
    }
    return ok;
}

#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY)
bool testFusedProjMixedWeightLayouts() {
    const std::vector<std::vector<int>> shapes = {
        {128, 64, 32},     {32, 128, 64},     {64, 32, 128},     {128, 64, 32, 32},
        {32, 128, 64, 32}, {32, 32, 128, 64}, {64, 32, 32, 128},
    };
    bool success = true;
    for (int bits : {4, 8}) {
        for (bool hasLn : {false, true}) {
            for (const auto& ocs : shapes) {
                int layoutMask = 0;
                for (size_t p = 0; p < ocs.size(); ++p) {
                    if (ocs[p] >= 64)
                        layoutMask |= 1 << p;
                }
                const auto tag = "mixed_weight_layout_q" + std::to_string(bits) + "_p" + std::to_string(ocs.size()) +
                                 "_mask" + std::to_string(layoutMask) + (hasLn ? "_ln" : "");
                MNN_PRINT("FusedProj %s\n", tag.c_str());
                if (!runQuantLNCase(std::vector<int>(ocs.size(), bits), ocs, tag.c_str(), 1, 512, 64, 0.25f / 512,
                                    hasLn, 0.005f, true)) {
                    success = false;
                }
            }
            // Q8 permits K inference from byte weights; inferred K keeps that lane in the old layout.
            if (bits == 8) {
                for (int inferredInputMask : {1, 2}) {
                    const auto tag = "mixed_weight_layout_gateup_q8_mask" + std::to_string(3 ^ inferredInputMask) +
                                     (hasLn ? "_ln" : "");
                    MNN_PRINT("FusedProj %s\n", tag.c_str());
                    if (!runQuantLNCase({8, 8}, {128, 128}, tag.c_str(), 1, 512, 64, 0.25f / 512, hasLn, 0.005f, true,
                                        inferredInputMask)) {
                        success = false;
                    }
                }
            }
        }
    }
    return success;
}
#endif

// Uniform 4-bit q/k/v + LN: projection fusion succeeds, the LN folds into the
// leader — the actual fused dispatch.
class FusedQKVLNQuantTest : public MNNTestCase {
public:
    virtual ~FusedQKVLNQuantTest() = default;
    virtual bool run(int precision) {
        return runQuantLNCase({4, 4, 4}, {64, 16, 16}, "qkv_ln_quant");
    }
};
MNNTestSuiteRegister(FusedQKVLNQuantTest, "op/fused_qkv_ln_quant");

// Uniform 4-bit q/k/v + LN at the 0.6b decode shape: 16 quant blocks, above
// the narrow split-K ceiling, so the fused QKV GEMV routes to the unsplit
// single-stream body (the path the ceiling default change flipped).
class FusedQKVLNQuant16BlockTest : public MNNTestCase {
public:
    virtual ~FusedQKVLNQuant16BlockTest() = default;
    virtual bool run(int precision) {
        const int shapes[][3] = {{2048, 1024, 1024}, {2047, 1024, 1024},
                                 {2048, 1023, 1024}, {2048, 1024, 1023}};
        for (const auto& shape : shapes) {
            if (!runQuantLNCase({4, 4, 4}, {shape[0], shape[1], shape[2]},
                                "qkv_ln_quant_b16", 1, 1024, 64)) {
                return false;
            }
        }
        return runQuantLNCase({4, 4, 4}, {2048, 1024, 1024}, "qkv_ln_quant_b32", 1, 1024, 32);
    }
};
MNNTestSuiteRegister(FusedQKVLNQuant16BlockTest, "op/fused_qkv_ln_quant_b16");

// Uniform 4-bit q/k/v + LN at a prefill sequence length: the non-dual M64
// fused-quant tile (QKV fusion is decode-only, so each projection dispatches
// its own kernel), exercising the shared staging loop without the gate/up
// dual accumulator.
class FusedQKVLNQuantPrefillTest : public MNNTestCase {
public:
    virtual ~FusedQKVLNQuantPrefillTest() = default;
    virtual bool run(int precision) {
        return runQuantLNCase({4, 4, 4}, {64, 16, 16}, "qkv_ln_quant_prefill", 256);
    }
};
MNNTestSuiteRegister(FusedQKVLNQuantPrefillTest, "op/fused_qkv_ln_quant_prefill");

// Same prefill shapes with 8-bit weights: the W8 staging branch (four scalar
// char4 loads) instead of Q4's wide uint2 load. Oracle for the M64 fused-quant
// tile at bits==8 -- must stay correct whether or not the host routes W8 there,
// and covers the oc tail plus a blocksize-64 K split.
class FusedQKVLNQuant8PrefillTest : public MNNTestCase {
public:
    virtual ~FusedQKVLNQuant8PrefillTest() = default;
    virtual bool run(int precision) {
        return runQuantLNCase({8, 8, 8}, {64, 16, 16}, "qkv_ln_quant8_prefill", 256, 128, 32, 0.002f, true, 0.05f) &&
               runQuantLNCase({8, 8, 8}, {96, 40, 40}, "qkv_ln_quant8_prefill_tail", 256, 192, 64,
                              0.25f / 192, true, 0.05f);
    }
};
MNNTestSuiteRegister(FusedQKVLNQuant8PrefillTest, "op/fused_qkv_ln_quant8_prefill");

// 4-bit gate/up + LN: the GATE_UP_FUSED × LN_FUSED pipeline.
class FusedGateUpLNQuantTest : public MNNTestCase {
public:
    virtual ~FusedGateUpLNQuantTest() = default;
    virtual bool run(int precision) {
        return runQuantLNCase({4, 4}, {64, 64}, "gateup_ln_quant");
    }
};
MNNTestSuiteRegister(FusedGateUpLNQuantTest, "op/fused_gateup_ln_quant");

// 4-bit gate/up + LN at decode shapes whose K splits: blockCount 16 drives
// GEMV_SG_OC_QUADS_2_KSPLIT, and the blocksize-64 variant additionally puts
// 16 C4 quads in every quant block.
class FusedGateUpLNQuantSplitKTest : public MNNTestCase {
public:
    virtual ~FusedGateUpLNQuantSplitKTest() = default;
    virtual bool run(int precision) {
        return runQuantLNCase({4, 4}, {64, 64}, "gateup_ln_quant_splitk", 1, 512, 32);
    }
};
MNNTestSuiteRegister(FusedGateUpLNQuantSplitKTest, "op/fused_gateup_ln_quant_splitk");

class FusedGateUpLNQuantSplitKBlock64Test : public MNNTestCase {
public:
    virtual ~FusedGateUpLNQuantSplitKBlock64Test() = default;
    virtual bool run(int precision) {
        return runQuantLNCase({4, 4}, {64, 64}, "gateup_ln_quant_splitk_block64", 1, 1024, 64);
    }
};
MNNTestSuiteRegister(FusedGateUpLNQuantSplitKBlock64Test, "op/fused_gateup_ln_quant_splitk_block64");

class FusedGateUpLNQuantBlock64ShapesTest : public MNNTestCase {
public:
    bool run(int precision) override {
        const int shapes[][2] = {{1024, 3072}, {1024, 3584}, {2048, 6144}, {2560, 9216}, {2560, 9728}, {1024, 3071},
                                 {1024, 3583}, {2048, 6143}, {2560, 9215}, {2560, 9727}, {704, 2048},  {768, 2048},
                                 {896, 4864},  {1536, 4096}, {3584, 2048}, {4096, 2048}, {5120, 2048}};
        for (const auto& shape : shapes) {
            const std::string tag = "gateup_ln_quant_block64_" + std::to_string(shape[0]) + "_" +
                                    std::to_string(shape[1]);
            if (!runQuantLNCase({4, 4}, {shape[1], shape[1]}, tag.c_str(), 1, shape[0], 64, 0.25f / shape[0])) {
                return false;
            }
        }
        return true;
    }
};
MNNTestSuiteRegister(FusedGateUpLNQuantBlock64ShapesTest, "op/fused_gateup_ln_quant_block64_shapes");

class FusedGateUpQuantNarrowTest : public MNNTestCase {
public:
    bool run(int precision) override {
        return runQuantLNCase({4, 4}, {6144, 6144}, "gateup_narrow_ln", 1, 2048, 64, 0.25f / 2048) &&
               runQuantLNCase({4, 4}, {6144, 6144}, "gateup_narrow_no_ln", 1, 2048, 64, 0.25f / 2048, false) &&
               runQuantLNCase({4, 4}, {6144, 6144}, "gateup_narrow_block32", 1, 2048, 32, 0.25f / 2048);
    }
};
MNNTestSuiteRegister(FusedGateUpQuantNarrowTest, "op/fused_gateup_quant_narrow");

// Same pipeline at a prefill sequence length: the M64 fused-quant tile, where
// one dispatch accumulates both projections' tiles and applies silu-mul in
// registers instead of materializing the gate tensor.
class FusedGateUpLNQuantPrefillTest : public MNNTestCase {
public:
    virtual ~FusedGateUpLNQuantPrefillTest() = default;
    virtual bool run(int precision) {
        // Exercise both SME and NEON channel ranges and a partial final token tile.
        return runQuantLNCase({4, 4}, {64, 64}, "gateup_ln_quant_prefill", 256) &&
               runQuantLNCase({4, 4}, {1024, 1024}, "gateup_ln_quant_prefill_tail", 65, 128, 64,
                              0.25f / 128, true, 0.05f);
    }
};
MNNTestSuiteRegister(FusedGateUpLNQuantPrefillTest, "op/fused_gateup_ln_quant_prefill");

// 8-bit gate/up at prefill lengths: the dual-accumulator epilogue (two N=32
// tiles, silu-mul in registers) on W8 operands. seq==64 is the M64 admission
// boundary, and the oc==96 case leaves a tail in the second N tile.
class FusedGateUpLNQuant8PrefillTest : public MNNTestCase {
public:
    virtual ~FusedGateUpLNQuant8PrefillTest() = default;
    virtual bool run(int precision) {
        return runQuantLNCase({8, 8}, {64, 64}, "gateup_ln_quant8_prefill", 256, 128, 32, 0.002f, true, 0.05f) &&
               runQuantLNCase({8, 8}, {64, 64}, "gateup_ln_quant8_prefill_seq64", 64, 128, 32, 0.002f, true, 0.05f) &&
               runQuantLNCase({8, 8}, {64, 64}, "gateup_ln_quant8_prefill_b64", 256, 128, 64, 0.002f, true, 0.05f) &&
               runQuantLNCase({8, 8}, {96, 96}, "gateup_ln_quant8_prefill_tail", 256, 192, 32,
                              0.25f / 192, true, 0.05f);
    }
};
MNNTestSuiteRegister(FusedGateUpLNQuant8PrefillTest, "op/fused_gateup_ln_quant8_prefill");

// Mixed 4/8-bit q/k/v + LN: the group GEMV rejects the quant-layout mismatch,
// so the LN fold must be skipped and the LayerNorm dispatched separately —
// wrong output here means the projection-fusion result was ignored again.
class FusedQKVLNQuantMixedTest : public MNNTestCase {
public:
    virtual ~FusedQKVLNQuantMixedTest() = default;
    virtual bool run(int precision) {
        return runQuantLNCase({4, 8, 4}, {64, 16, 16}, "qkv_ln_quant_mixed");
    }
};
MNNTestSuiteRegister(FusedQKVLNQuantMixedTest, "op/fused_qkv_ln_quant_mixed");

// Uniform 4-bit 4-projection group + LN: the QKV_FUSED_4PROJ × LN_FUSED pipeline
// that Qwen3.5 linear-attention layers use (qkv/z/b/a share one LN input).
// The 2/3-bit P4 variants are separate shader builds but have no case here:
// makeQuantConv's reference dequantization only has 4 levels at 2 bits and
// drifts past checkOutLoose's tolerance on CPU as well.
class FusedQKVP4LNQuantTest : public MNNTestCase {
public:
    virtual ~FusedQKVP4LNQuantTest() = default;
    virtual bool run(int precision) {
        return runQuantLNCase({4, 4, 4, 4}, {64, 16, 16, 16}, "qkv_p4_ln_quant");
    }
};
MNNTestSuiteRegister(FusedQKVP4LNQuantTest, "op/fused_qkv_p4_ln_quant");

class FusedQKVP4LNQuantBlock64ShapesTest : public MNNTestCase {
public:
    bool run(int precision) override {
        const int shapes[][5] = {{1024, 2048, 512, 512, 2048}, {1024, 6144, 2048, 16, 16},
                                 {2048, 2048, 512, 512, 2048}, {2048, 6144, 2048, 16, 16},
                                 {2560, 4096, 1024, 1024, 4096}, {2560, 8192, 4096, 32, 32}};
        for (const auto& shape : shapes) {
            const std::vector<int> ocs(shape + 1, shape + 5);
            for (int tail = -1; tail < 4; ++tail) {
                auto current = ocs;
                if (tail >= 0) {
                    --current[tail];
                }
                const std::string tag = "qkv_p4_ln_quant_block64_" + std::to_string(shape[0]) + "_" +
                                        std::to_string(shape[1]) + "_tail_" + std::to_string(tail);
                if (!runQuantLNCase({4, 4, 4, 4}, current, tag.c_str(), 1,
                                    shape[0], 64, 0.25f / shape[0])) {
                    return false;
                }
            }
            if (!runQuantLNCase({4, 4, 4, 4}, ocs, "qkv_p4_ln_quant_block32",
                                1, shape[0], 32, 0.25f / shape[0])) {
                return false;
            }
            if (!runQuantLNCase({4, 4, 4, 4}, ocs, "qkv_p4_no_ln_quant_block64",
                                1, shape[0], 64, 0.25f / shape[0], false)) {
                return false;
            }
        }
        return true;
    }
};
MNNTestSuiteRegister(FusedQKVP4LNQuantBlock64ShapesTest, "op/fused_qkv_p4_ln_quant_block64_shapes");

class FusedQKVP5LNQuantTest : public MNNTestCase {
public:
    bool run(int precision) override {
        const std::vector<int> bits(5, 4);
        return runQuantLNCase(bits, {4096, 512, 512, 4096, 640}, "qkv_p5_qwen4", 1, 2048, 64,
                              0.25f / 2048, true, 0.08f) &&
               runQuantLNCase(bits, {64, 16, 16, 64, 40}, "qkv_p5_prefill", 64, 128, 32,
                              0.25f / 128, false, 0.08f) &&
               runQuantLNCase({4, 4, 4, 4, 8}, {64, 16, 16, 64, 40}, "qkv_p5_mixed", 1, 128, 32,
                              0.25f / 128, true, 0.08f);
    }
};
MNNTestSuiteRegister(FusedQKVP5LNQuantTest, "op/fused_qkv_p5_ln_quant");

class FusedQKVP5WQuantMetalTest : public MNNTestCase {
public:
    bool run(int precision) override {
        if ((MNNForwardType)MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_METAL) {
            MNNTestSuite::get()->skipped++;
            return true;
        }
        for (int bits : {2, 3, 4, 8}) {
            const std::vector<int> members(5, bits);
            const float tolerance = bits <= 3 ? 0.08f : 0.05f;
            if (!runQuantLNCase(members, {128, 64, 64, 128, 80}, "qkv_p5_splitk", 1, 1024, 64,
                                0.25f / 1024, true, tolerance) ||
                !runQuantLNCase(members, {512, 128, 128, 512, 192}, "qkv_p5_wide_prefill", 128, 512, 64,
                                0.25f / 512, true, tolerance) ||
                !runQuantLNCase(members, {64, 16, 16, 64, 33}, "qkv_p5_tail", 3, 128, 32,
                                0.25f / 128, false, tolerance)) {
                return false;
            }
        }
        return true;
    }
};
MNNTestSuiteRegister(FusedQKVP5WQuantMetalTest, "op/fused_qkv_p5_wquant_metal");

class FusedWidePrefillMergeTest : public MNNTestCase {
public:
    bool run(int precision) override {
        struct Case {
            std::vector<int> ocs;
            const char* tag;
            bool hasLn;
        };
        const std::vector<Case> cases = {
            {{256, 128, 128}, "wide_prefill_all", true},
            {{256, 128, 128}, "wide_prefill_all_noln", false},
            {{256, 128, 32, 32}, "wide_prefill_partial", true},
            {{256, 128, 32, 32}, "wide_prefill_partial_noln", false},
            {{8192, 4096, 32, 32}, "wide_prefill_linattn", true},
            {{32, 256, 128}, "wide_prefill_tiny_leader", true},
            {{256, 128, 30, 30}, "wide_prefill_oc_tail", true},
        };
        for (const auto& c : cases) {
            const std::vector<int> bits(c.ocs.size(), 4);
            if (!runQuantLNCase(bits, c.ocs, c.tag, 128, 512, 64, 0.25f / 512, c.hasLn)) {
                return false;
            }
        }
        return true;
    }
};
MNNTestSuiteRegister(FusedWidePrefillMergeTest, "op/fused_wide_prefill_merge");

// Decode QKV (merged weights + split-K) and GateUp+SiLU (split-K) across W2/W3/W4/W8
// in both FP16 and FP32.
class FusedDecodeWQuantBitsMetalTest : public MNNTestCase {
public:
    bool run(int precision) override {
        if ((MNNForwardType)MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_METAL) {
            MNNTestSuite::get()->skipped++;
            return true;
        }
        for (int bits : {2, 3, 4, 8}) {
            const float relTol = (bits <= 3) ? 0.08f : 0.05f;
            const std::string tagPrefix = "decode_w" + std::to_string(bits);
            if (!runQuantLNCase({bits, bits, bits}, {128, 64, 64}, (tagPrefix + "_qkv_b8").c_str(), 1, 512, 64,
                                0.25f / 512, true, relTol)) {
                return false;
            }
            if (!runQuantLNCase({bits, bits, bits}, {256, 128, 128}, (tagPrefix + "_qkv_b16_noln").c_str(), 1, 1024,
                                64, 0.25f / 1024, false, relTol)) {
                return false;
            }
            if (!runQuantLNCase({bits, bits}, {128, 128}, (tagPrefix + "_gateup_b8").c_str(), 1, 512, 64,
                                0.25f / 512, true, relTol)) {
                return false;
            }
            if (!runQuantLNCase({bits, bits}, {256, 256}, (tagPrefix + "_gateup_b16").c_str(), 1, 1024, 64,
                                0.25f / 1024, true, relTol)) {
                return false;
            }
            // Fresh-module GateUpDual prefill (verifies deferred mGate/mUp acquisition).
            if (!runQuantLNCase({bits, bits}, {128, 128}, (tagPrefix + "_gateup_dual_prefill").c_str(), 64, 512, 64,
                                0.25f / 512, true, relTol)) {
                return false;
            }
        }
        return true;
    }
};
MNNTestSuiteRegister(FusedDecodeWQuantBitsMetalTest, "op/fused_decode_wquant_bits_metal");

#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR) && defined(MNN_LOW_MEMORY)
// Compare against independent projections with the same FP8 arithmetic, including
// resize round trips and repeated forwards that can replay recorded encodes.
static bool runFp8InputPackCase(const std::vector<int>& bits, const std::vector<int>& ocs, bool hasLn, int ic = 192,
                                int blockSize = 64, bool variedAffine = false, bool fp8 = true) {
    const bool gateUp = bits.size() == 2;
    auto status = MNNTestSuite::get()->pStaus;
    BackendConfig backendConfig;
    backendConfig.precision = (BackendConfig::PrecisionMode)status.precision;
    backendConfig.memory = BackendConfig::Memory_Low;
    auto executor = Executor::newExecutor((MNNForwardType)status.forwardType, backendConfig, 1);
    ExecutorScope scope(executor);
    ScheduleConfig config;
    config.type = (MNNForwardType)status.forwardType;
    config.backendConfig = &backendConfig;
    config.numThread = 1;
    auto makeRuntime = [&]() {
        std::shared_ptr<Executor::RuntimeManager> rt(Executor::RuntimeManager::createRuntimeManager(config));
        rt->setHint(Interpreter::FLOAT_COMPUTE_FORMAT,
            int(fp8 ? FloatFormat::FP8_E4M3 : FloatFormat::Auto));
        return rt;
    };
    auto x = _Input({1, ic, 1, 1}, NC4HW4);
    auto residual = _Input({1, ic, 1, 1}, NC4HW4);
    std::vector<VARP> inputs = hasLn ? std::vector<VARP>{residual, x} : std::vector<VARP>{x};
    std::unique_ptr<OpT> op(new OpT);
    op->type = OpType_FusedLinear;
    op->main.type = OpParameter_FusedLinearParam;
    op->main.value = new FusedLinearParamT;
    op->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
    auto param = op->main.AsFusedLinearParam();
    param->act_silu_mul = gateUp;
    param->has_ln = hasLn;
    VARP projInput = x, sum;
    if (hasLn) {
        param->ln.reset(new LayerNormT);
        param->ln->epsilon = 1e-5f;
        param->ln->gamma = std::vector<float>(ic, 0.9f);
        param->ln->beta = std::vector<float>(ic, 0.0f);
        if (variedAffine) {
            for (int c = 0; c < ic; ++c) {
                param->ln->gamma[c] += (c % 7 - 3) * 0.03125f;
                param->ln->beta[c] = (c % 5 - 2) * 0.015625f;
            }
        }
        param->ln->axis = {-1};
        param->ln->useRMSNorm = true;
        std::unique_ptr<OpT> ln(new OpT);
        ln->type = OpType_LayerNorm;
        ln->main.type = OpParameter_LayerNorm;
        ln->main.value = new LayerNormT(*param->ln);
        ln->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
        auto expr = Expr::create(std::move(ln), inputs, 2);
        sum = Variable::create(expr, 0);
        projInput = Variable::create(expr, 1);
    }
    std::vector<VARP> references;
    for (int i = 0; i < (int)bits.size(); ++i) {
        std::vector<float> recon, bias;
        param->convs.push_back(makeQuantConv(ic, ocs[i], bits[i], blockSize, i + 1, recon, bias));
        std::unique_ptr<OpT> conv(new OpT);
        conv->type = OpType_Convolution;
        conv->main.type = OpParameter_Convolution2D;
        conv->main.value = makeQuantConv(ic, ocs[i], bits[i], blockSize, i + 1, recon, bias).release();
        conv->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
        references.push_back(Variable::create(Expr::create(std::move(conv), {projInput})));
    }
    if (gateUp) {
        std::unique_ptr<OpT> mul(new OpT);
        mul->type = OpType_BinaryOp;
        mul->main.type = OpParameter_BinaryOp;
        mul->main.value = new BinaryOpT;
        mul->main.AsBinaryOp()->opType = BinaryOpOperation_MUL_SILU;
        mul->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
        references = {Variable::create(Expr::create(std::move(mul), {references[1], references[0]}))};
    }
    if (hasLn) {
        references.push_back(sum);
    }
    auto expr = Expr::create(std::move(op), inputs, (int)references.size());
    std::vector<VARP> fused;
    for (int i = 0; i < (int)references.size(); ++i) {
        fused.push_back(Variable::create(expr, i));
    }
    std::vector<std::string> inputNames;
    for (int i = 0; i < (int)inputs.size(); ++i) {
        inputNames.push_back("input_" + std::to_string(i));
        inputs[i]->setName(inputNames.back());
    }
    std::vector<std::string> outputNames;
    for (int i = 0; i < (int)fused.size(); ++i) {
        outputNames.push_back("output_" + std::to_string(i));
        fused[i]->setName(outputNames.back());
        references[i]->setName(outputNames.back());
    }
    auto fusedBuffer = Variable::save(fused);
    auto referenceBuffer = Variable::save(references);
    std::shared_ptr<Module> module(
        Module::load(inputNames, outputNames, (uint8_t*)fusedBuffer.data(), fusedBuffer.size(), makeRuntime()));
    std::shared_ptr<Module> reference(
        Module::load(inputNames, outputNames, (uint8_t*)referenceBuffer.data(), referenceBuffer.size(), makeRuntime()));
    if (!module || !reference) {
        MNN_ERROR("FP8 pack test failed at %d (LN=%d, bits=%d/%d)\n", __LINE__, hasLn, bits[0], bits[1]);
        return false;
    }
    // Keep varied-affine coverage on the prefill producer; decode LN folding is a separate path.
    const std::vector<int> sequences = variedAffine ? std::vector<int>{65, 64, 512, 2048, 65}
        : std::vector<int>{65, 1, 8, 32, 63, 64, 65, 512, 2048, 1, 65};
    for (int seq : sequences) {
        for (int iteration = 0; iteration < 5; ++iteration) {
            std::vector<VARP> values;
            for (int i = 0; i < (int)inputs.size(); ++i) {
                auto v = _Input({seq, ic, 1, 1}, NC4HW4);
                auto ptr = v->writeMap<float>();
                for (int j = 0; j < seq * ic; ++j) {
                    ptr[j] = ((j * 7 + iteration * 11 + i * 3) % 29 - 14) * 0.03125f;
                }
                v->unMap();
                values.push_back(v);
            }
            auto actual = module->onForward(values);
            std::vector<std::vector<float>> saved;
            for (auto out : actual) {
                auto ptr = out->readMap<float>();
                if (!ptr) {
                    MNN_ERROR("FP8 pack test failed at %d (LN=%d, bits=%d/%d)\n", __LINE__, hasLn, bits[0], bits[1]);
                    return false;
                }
                saved.emplace_back(ptr, ptr + out->getInfo()->size);
            }
            auto expected = reference->onForward(values);
            if (actual.size() != fused.size() || expected.size() != fused.size()) {
                return false;
            }
            for (int i = 0; i < (int)expected.size(); ++i) {
                auto ptr = expected[i]->readMap<float>();
                if (!ptr || saved[i].size() != expected[i]->getInfo()->size) {
                    MNN_ERROR("FP8 pack test failed at %d (LN=%d, bits=%d/%d)\n", __LINE__, hasLn, bits[0], bits[1]);
                    return false;
                }
                float maxVal = 1e-3f;
                for (int j = 0; j < (int)saved[i].size(); ++j) {
                    maxVal = std::max(maxVal, fabsf(ptr[j]));
                }
                for (int j = 0; j < (int)saved[i].size(); ++j) {
                    // Also runs on devices without FP8, where FP16 fusion can change the reduction order.
                    const float tol = 0.005f * maxVal;
                    if (!std::isfinite(saved[i][j]) || !std::isfinite(ptr[j]) || fabsf(saved[i][j] - ptr[j]) > tol) {
                        MNN_ERROR("FP8 pack seq=%d iter=%d out=%d at=%d got=%g ref=%g\n", seq, iteration, i, j,
                                  saved[i][j], ptr[j]);
                        MNN_ERROR("FP8 pack test failed at %d (LN=%d, bits=%d/%d)\n", __LINE__, hasLn, bits[0],
                                  bits[1]);
                        return false;
                    }
                }
            }
        }
        if (seq == 512) {
            module.reset(Module::clone(module.get(), true));
            if (!module) {
                MNN_ERROR("FP8 pack test failed at %d (LN=%d, bits=%d/%d)\n", __LINE__, hasLn, bits[0], bits[1]);
                return false;
            }
        }
    }
    return true;
}

class FusedProjFp8InputPackTest : public MNNTestCase {
public:
    bool run(int precision) override {
        if (MNNTestSuite::get()->pStaus.forwardType != MNN_FORWARD_METAL ||
            MNNTestSuite::get()->pStaus.precision != BackendConfig::Precision_Low) {
            MNNTestSuite::get()->skipped++;
            return true;
        }
        for (bool hasLn : {false, true}) {
            for (const auto& bits : std::vector<std::vector<int>>{{4, 4}, {8, 8}, {4, 8}, {2, 4}, {4, 2}}) {
                if (!runFp8InputPackCase(bits, {128, 128}, hasLn)) {
                    return false;
                }
            }
            if (!runFp8InputPackCase({4, 4, 4}, {128, 64, 32}, hasLn) ||
                !runFp8InputPackCase({4, 4}, {68, 68}, hasLn, 192, 32) ||
                !runFp8InputPackCase({8, 8}, {68, 68}, hasLn, 192, 32) ||
                !runFp8InputPackCase({4, 4}, {128, 128}, hasLn, 128, 16)) {
                return false;
            }
            for (const auto& bits : std::vector<std::vector<int>>{{4, 4, 4, 4}, {8, 4, 2, 4}, {2, 4, 4, 8}}) {
                if (!runFp8InputPackCase(bits, {128, 64, 32, 65}, hasLn)) {
                    return false;
                }
            }
        }
        // The 2048-token iteration fills the paired Gate/Up grid; compare every channel with separate projections.
        if (!runFp8InputPackCase({4, 4}, {512, 512}, true, 256, 64, true) ||
            !runFp8InputPackCase({4, 4}, {128, 128}, true, 192, 64, true) ||
            !runFp8InputPackCase({4, 4, 4, 4}, {128, 64, 32, 65}, true, 192, 64, true)) {
            return false;
        }
        return true;
    }
};
MNNTestSuiteRegister(FusedProjFp8InputPackTest, "metal/fp8/fused_proj_pack");
#endif

#endif
