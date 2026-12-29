//
//  MoELayerSpeed.cpp
//  MNNTests
//
//  Created by MNN on 2026/12/26.
//  Copyright © 2026, Alibaba Group Holding Limited
//

// ./run_test.out speed/MoELayer 1 2  (Metal) or 3 2 68 (OpenCL Buffer).
// MNN_CHAIN_LAYERS, MNN_CHAIN_ROUNDS and MNN_IDX_BITS override the defaults.
// MNN_CHAIN_SEQ selects a single length instead of the default prefill -> decode transition.
#if defined(MNN_SUPPORT_TRANSFORMER_FUSE) && defined(MNN_EXPERT_STREAMING)
#include "MNNTestSuite.h"
#include "MNN_generated.h"
#include "RuntimeAttr.hpp"
#include "core/ExpertOffload.hpp"
#include "core/IDSTEncoder.hpp"
#include "module/StaticModule.hpp"
#include <MNN/expr/ExprCreator.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>

using namespace MNN;
using namespace MNN::Express;

namespace {
constexpr int hidden = 768, intermediate = 384, experts = 32, topK = 4, block = 64;
using Clock = std::chrono::steady_clock;

// Each layer owns distinct external banks. Adjacent projections share the same TopK edge,
// allowing Metal to hand off the gate/up lease to down as it does in a converted graph.
VARP projection(const std::string& name, const VARPS& args, int bits, std::mt19937& rng, std::ofstream& file) {
    const bool down = args.size() == 3;
    const int ic = down ? intermediate : hidden;
    const int oc = down ? hidden : 2 * intermediate;
    std::unique_ptr<OpT> op(new OpT);
    op->type = OpType_IndexedLinear;
    op->name = name;
    op->defaultDimentionFormat = MNN_DATA_FORMAT_NCHW;
    op->main.type = OpParameter_IndexedLinearParam;
    auto param = new IndexedLinearParamT;
    op->main.value = param;
    param->inputMode = down ? 1 : 0;
    param->fusedActivation = down ? -1 : UnaryOpOperation_SILU;
    param->routeWeight = down ? 3 : 0;
    param->routeScale = 1.0f;
    param->routeEps = 0.0f;
    const int halfRange = 1 << (bits - 1);
    std::vector<int8_t> codes(ic * oc);
    std::vector<float> scales(ic * oc / block, 1.0f / (halfRange * std::sqrt(float(ic))));
    for (int e = 0; e < experts; ++e) {
        std::unique_ptr<Convolution2DT> conv(new Convolution2DT);
        conv->common.reset(new Convolution2DCommonT);
        conv->common->inputCount = ic;
        conv->common->outputCount = oc;
        conv->common->kernelX = conv->common->kernelY = conv->common->group = 1;
        for (auto& code : codes) {
            code = int(rng() % (2 * halfRange)) - halfRange;
        }
        conv->quanParameter = IDSTEncoder::encode(nullptr, scales, block, int(scales.size()), false,
                                                  codes.data(), -halfRange, {bits, false, 32});
        auto& q = *conv->quanParameter;
        const int64_t bytes = q.buffer.size(), alphaBytes = q.alpha.size() * sizeof(float);
        conv->external = {int64_t(file.tellp()), bytes, alphaBytes, 0};
        file.write(reinterpret_cast<const char*>(q.buffer.data()), bytes);
        file.write(reinterpret_cast<const char*>(q.alpha.data()), alphaBytes);
        q.buffer.clear();
        q.alpha.clear();
        param->linears.emplace_back(std::move(conv));
    }
    auto result = Variable::create(Expr::create(std::move(op), args));
    result->setName(name);
    return result;
}

VARP buildLayers(int layers, int bits, std::ofstream& file) {
    std::mt19937 rng(42);
    auto x = _Input({1, hidden}, NCHW);
    x->setName("x");
    for (int i = 0; i < layers; ++i) {
        const auto prefix = "/layers." + std::to_string(i) + "/mlp/";
        // Rotate the router channels per layer. Well separated logits keep FP16 and FP32 top-k stable.
        std::vector<float> router(hidden * experts, 0.0f);
        for (int e = 0; e < experts; ++e) {
            router[e * hidden + (e + i * 7) % experts] = 1.0f;
        }
        auto logits = _MatMul(x, _Const(router.data(), {experts, hidden}, NCHW), false, true);
        // TopKV2 inherits the index layout from its K tensor.
        auto ids = _TopKV2(logits, _Const(&topK, {}, NCHW, halide_type_of<int>()))[1];
        auto up = projection(prefix + "gate_up", {x, ids}, bits, rng, file);
        auto down = projection(prefix + "down", {up, ids, logits}, bits, rng, file);
        x = x + _Reshape(_Convert(down, NCHW), {-1, hidden});
    }
    x->setName("y");
    return x;
}

int countProjections(const Module* module, int backend) {
    int count = 0;
    if (module->type() == "StaticModule") {
        auto session = static_cast<const StaticModule*>(module)->getSession();
        for (const auto& info : session->getPipelineInfo(0).ops) {
            for (const auto& entry : info.executionCache) {
                if (entry.first->type() == OpType_IndexedLinear && entry.second && entry.second->backend() &&
                    entry.second->backend()->type() == backend) {
                    ++count;
                }
            }
        }
    }
    for (const auto& child : module->getChildren()) {
        count += countProjections(child.get(), backend);
    }
    return count;
}

class MoELayerSpeed : public MNNTestCase {
public:
    bool run(int precision) override {
        const auto status = MNNTestSuite::get()->pStaus;
        if (status.forwardType != MNN_FORWARD_METAL && status.forwardType != MNN_FORWARD_OPENCL) {
            MNN_PRINT("MoELayer requires Metal (1) or OpenCL Buffer (3).\n");
            ++MNNTestSuite::get()->skipped;
            return true;
        }
        auto option = [](const char* key, int fallback) {
            const char* value = std::getenv(key);
            return value ? std::atoi(value) : fallback;
        };
        const int layers = option("MNN_CHAIN_LAYERS", 3), tokens = option("MNN_CHAIN_SEQ", 64);
        std::vector<int> lengths{tokens};
        if (!std::getenv("MNN_CHAIN_SEQ")) {
            lengths.push_back(1);
        }
        const int rounds = option("MNN_CHAIN_ROUNDS", 10), bits = option("MNN_IDX_BITS", 4);
        if (layers < 1 || tokens < 1 || rounds < 1 || (bits != 4 && bits != 8)) {
            return false;
        }
        BackendConfig backend;
        backend.memory = BackendConfig::Memory_Low;
        backend.precision = static_cast<BackendConfig::PrecisionMode>(status.precision);
        ScheduleConfig schedule;
        schedule.type = static_cast<MNNForwardType>(status.forwardType);
        schedule.backendConfig = &backend;
        schedule.numThread = std::max(status.thread, 1);
        if (schedule.type == MNN_FORWARD_OPENCL) {
            schedule.numThread = (schedule.numThread & ~MNN_GPU_MEMORY_IMAGE) | MNN_GPU_MEMORY_BUFFER;
        }
        std::shared_ptr<Executor::RuntimeManager> runtime(Executor::RuntimeManager::createRuntimeManager(schedule),
                                                           Executor::RuntimeManager::destroy);
        if (!runtime) {
            return false;
        }
        const auto* inside = runtime->getInside();
        ExpertOffloadLoader::OffloadSpec spec;
        spec.sourcePath = spec.sourceFilePath = "moe_" + std::to_string(Clock::now().time_since_epoch().count()) + ".weight";
        spec.artifactPath = spec.sourcePath + ".offload";
        spec.config.budgetBytes = (bits == 4 ? 4 : 8) << 20;
        spec.config.prefetchTopK = 0;
        struct Cleanup {
            std::string source, artifact;
            ~Cleanup() {
                std::remove(source.c_str());
                if (!artifact.empty()) {
                    std::remove(artifact.c_str());
                }
            }
        } cleanup{spec.sourcePath, {}};
        std::ofstream file(spec.sourcePath, std::ios::binary);
        if (!file) {
            return false;
        }
        auto graph = Variable::save({buildLayers(layers, bits, file)});
        file.close();
        if (!file) {
            return false;
        }
        spec.graphBytes = reinterpret_cast<const uint8_t*>(graph.data());
        spec.graphSize = graph.size();
        Module::Config config;
        config.rearrange = true;
        config.shapeMutable = true;
        MNN_PRINT("MoELayer backend=%d precision=%d layers=%d H=%d FFN=%d E=%d K=%d W%d budget=%lld bytes\n",
                  status.forwardType, status.precision, layers, hidden, intermediate, experts, topK, bits,
                  (long long)spec.config.budgetBytes);
        std::vector<std::vector<float>> references;
        for (bool stream : {false, true}) {
            ExpertOffloadLoader loader;
            auto context = std::make_shared<ModuleContext>();
            WeightStreamingPolicy* policy = nullptr;
            if (stream) {
                ErrorCode code = NO_ERROR;
                policy = context->add<WeightStreamingPolicy>(loader.open(spec, inside->mRuntime, backend, code));
                if (!policy) {
                    MNN_ERROR("MoELayer: open failed %d\n", int(code));
                    return false;
                }
            }
            auto path = stream ? policy->externalLocator() : spec.sourcePath;
            std::unique_ptr<Module> module(inside->loadModule({"x"}, {"y"}, {spec.graphBytes, spec.graphSize, path.c_str()},
                                                            runtime, &config, context));
            if (!module || (stream && (!policy->resource || loader.finalize(*policy) != NO_ERROR ||
                                       loader.publish(*policy) != NO_ERROR))) {
                MNN_ERROR("MoELayer: %s load failed\n", stream ? "offload" : "resident");
                return false;
            }
            if (stream) {
                cleanup.artifact = policy->weights->path();
            }
            size_t ref = 0;
            for (int t : lengths) {
                auto input = _Input({t, hidden}, NCHW);
                std::vector<double> times;
                for (int pass = -3; pass < rounds; ++pass) {
                    auto data = input->writeMap<float>();
                    if (!data) {
                        return false;
                    }
                    for (int j = 0; j < t * hidden; ++j) {
                        data[j] = std::sin(float(j * 7 + pass)) * 0.25f;
                    }
                    for (int row = 0; row < t; ++row) {
                        for (int e = 0; e < experts; ++e) {
                            data[row * hidden + e] = float((e + row * 7 + pass + experts) % experts) / 8.0f;
                        }
                    }
                    const auto start = Clock::now();
                    auto outputs = module->onForward({input});
                    const auto* values = outputs.size() == 1 ? outputs[0]->readMap<float>() : nullptr;
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                    if (!values || outputs[0]->getInfo()->dim != std::vector<int>{t, hidden}) {
                        MNN_ERROR("MoELayer: invalid output T=%d pass=%d\n", t, pass);
                        return false;
                    }
                    if (pass == -3 && countProjections(module.get(), status.forwardType) != 2 * layers) {
                        MNN_ERROR("MoELayer: missing requested backend for expert projections\n");
                        return false;
                    }
                    if (pass < 0) {
                        continue;
                    }
                    times.push_back(ms);
                    if (!stream) {
                        references.emplace_back(values, values + t * hidden);
                    } else {
                        for (int j = 0; j < t * hidden; ++j) {
                            const float expected = references[ref][j];
                            const float tol = precision == 1 ? 1e-4f : 0.01f;
                            if (!std::isfinite(values[j]) || !std::isfinite(expected) ||
                                std::abs(values[j] - expected) > tol * (1.0f + std::abs(expected))) {
                                MNN_ERROR("MoELayer T=%d pass=%d index=%d: %f != %f\n", t, pass, j, values[j], expected);
                                return false;
                            }
                        }
                        ++ref;
                    }
                }
                std::sort(times.begin(), times.end());
                const double median = (times[(rounds - 1) / 2] + times[rounds / 2]) * 0.5;
                MNN_PRINT("MoELayer %s T=%d n=%d p50=%.3f ms p90=%.3f ms avg_layer=%.3f ms\n",
                          stream ? "offload" : "resident", t, rounds, median, times[(9 * rounds - 1) / 10], median / layers);
            }
        }
        return true;
    }
};
} // namespace
MNNTestSuiteRegister(MoELayerSpeed, "speed/MoELayer");
#endif
