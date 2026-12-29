//
//  QwenSparseAttentionTest.cpp
//  MNNTests
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include "core/SessionState.hpp"
#include <cmath>
#include <numeric>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/ExecutorScope.hpp>
#include <MNN/expr/Module.hpp>
#include "core/AttentionCommon.hpp"
#include "core/Backend.hpp"
#include "core/StatePolicies.hpp"
#include "RuntimeAttr.hpp"
#include "core/TensorUtils.hpp"
#include "MNN_generated.h"
#include "MNNTestSuite.h"

using namespace MNN;
using namespace MNN::Express;

namespace {

static std::shared_ptr<Executor::RuntimeManager> qsaRuntime() {
    ScheduleConfig config;
    BackendConfig backendConfig;
    const auto status = MNNTestSuite::get()->pStaus;
    config.type = static_cast<MNNForwardType>(status.forwardType);
    backendConfig.precision = static_cast<BackendConfig::PrecisionMode>(status.precision);
    config.backendConfig = &backendConfig;
    config.numThread = status.forwardType == MNN_FORWARD_OPENCL ? (MNN_GPU_MEMORY_BUFFER | MNN_GPU_TUNING_NONE)
                                                                : std::max(status.thread, 1);
    std::shared_ptr<Executor::RuntimeManager> runtime(Executor::RuntimeManager::createRuntimeManager(config));
    runtime->setMode(Interpreter::Session_Debug);
    return runtime;
}

struct QsaBackendCheck {
    QsaBackendCheck() {
        const auto status = MNNTestSuite::get()->pStaus;
        if (status.forwardType == MNN_FORWARD_OPENCL || status.forwardType == MNN_FORWARD_METAL) {
            BackendConfig bnConfig;
            bnConfig.memory = static_cast<BackendConfig::MemoryMode>(status.memory);
            bnConfig.precision = static_cast<BackendConfig::PrecisionMode>(status.precision);
            bnConfig.power = static_cast<BackendConfig::PowerMode>(status.power);
            const int threads = status.forwardType == MNN_FORWARD_OPENCL
                                    ? MNN_GPU_MEMORY_BUFFER | MNN_GPU_TUNING_NONE
                                    : std::max(status.thread, 1);
            auto executor = Executor::newExecutor((MNNForwardType)status.forwardType, bnConfig, threads);
            mScope.reset(new ExecutorScope(executor));
        }
        ExecutorScope::Current()->setCallBack(
            [this](const std::vector<Tensor*>&, const OperatorInfo* info) {
                return !skipAttention || !info || info->type() != "Attention";
            },
            [this](const std::vector<Tensor*>& outputs, const OperatorInfo* info) {
                if (info && (info->type() == "Attention" || info->type() == "SparseAttentionIndexer")) {
                    ++calls;
                    auto backend = outputs.empty() ? nullptr : TensorUtils::getDescribeOrigin(outputs[0])->getBackend();
                    const int expected = MNNTestSuite::get()->pStaus.forwardType;
                    const bool cpu =
                        backend && (backend->type() == MNN_FORWARD_CPU || backend->type() == MNN_FORWARD_CPU_EXTENSION);
                    const bool allowCPU =
                        expected == MNN_FORWARD_CPU || (allowSinkFallback && info->type() == "Attention");
                    valid = valid && backend && (backend->type() == expected || (cpu && allowCPU));
                }
                return !stopAfterIndexer || !info || info->type() != "SparseAttentionIndexer";
            });
    }
    ~QsaBackendCheck() { ExecutorScope::Current()->setCallBack(nullptr, nullptr); }
    int calls = 0;
    bool valid = true;
    bool skipAttention = false;
    bool stopAfterIndexer = false;
    bool allowSinkFallback = false;
    std::unique_ptr<ExecutorScope> mScope;
};

enum class IndexSource { QSA, Window, Explicit };

static std::shared_ptr<Module> qsaModule(std::shared_ptr<ModuleContext> context, bool cache, bool indexerCache, int budget = 4,
                                         IndexSource source = IndexSource::QSA, bool sink = false,
                                         std::shared_ptr<Executor::RuntimeManager> runtime = nullptr) {
    const int count = source == IndexSource::QSA ? 9 : 4 + int(sink || source == IndexSource::Explicit);
    VARPS inputs;
    std::vector<std::string> names;
    for (int i = 0; i < count; ++i) {
        names.push_back("input" + std::to_string(i));
        inputs.push_back(_Input());
        inputs.back()->setName(names.back());
    }
    if (source != IndexSource::Explicit) {
        OpT indexer;
        indexer.type = OpType_SparseAttentionIndexer;
        indexer.main.type = OpParameter_SparseAttentionIndexerParam;
        auto param = new SparseAttentionIndexerParamT;
        indexer.main.value = param;
        param->kv_cache = indexerCache;
        if (source == IndexSource::Window) {
            param->algorithm = SparseAttentionAlgorithm_SlidingWindow;
            param->window_size = budget;
            // Fixed resize on OpenCL and Vulkan requires an intermediate input.
            auto query = context ? inputs[0] : _Abs(inputs[0]);
            auto indices = Variable::create(Expr::create(&indexer, {query}));
            inputs.insert(inputs.begin() + 4, indices);
        } else {
            param->token_budget = budget;
            auto indices = Variable::create(Expr::create(&indexer, VARPS(inputs.begin() + 3, inputs.end())));
            inputs = {inputs[0], inputs[1], inputs[2], inputs[8], indices};
        }
    }
    OpT op;
    op.type = OpType_Attention;
    op.main.type = OpParameter_AttentionParam;
    op.main.value = new AttentionParamT;
    op.main.AsAttentionParam()->has_token_indices = true;
    op.main.AsAttentionParam()->kv_cache = cache;
    auto output = Variable::create(Expr::create(&op, inputs));
    output->setName("output");
    auto buffer = Variable::save({output});
    for (auto node : *GetNet(buffer.data())->oplists()) {
        const bool expected = node->type() == OpType_Attention ? cache :
            node->type() == OpType_SparseAttentionIndexer && source == IndexSource::QSA && indexerCache;
        if (usesSparseCache(node) != expected) {
            return nullptr;
        }
    }
    if (!runtime) {
        runtime = qsaRuntime();
    }
    return std::shared_ptr<Module>(runtime->getInside()->loadModule(names, {"output"},
        {reinterpret_cast<const uint8_t*>(buffer.data()), buffer.size()}, runtime, nullptr, std::move(context)));
}

static VARP filled(const std::vector<int>& shape, float value = 0.f) {
    auto input = _Input(shape, NCHW);
    std::fill_n(input->writeMap<float>(), input->getInfo()->size, value);
    return input;
}

struct QsaShape {
    int heads, kvHeads, dim, indexHeads, indexDim, ropeDim;

    VARPS inputs(int n, VARP mask) const {
        return {filled({1, n, heads, dim}),           filled({1, n, kvHeads, dim}), filled({1, n, kvHeads, dim}),
                filled({1, n, indexHeads, indexDim}), filled({1, n, indexDim}),     filled({indexDim}, 1.f),
                filled({1, n, ropeDim}, 1.f),         filled({1, n, ropeDim}),      mask};
    }
};

static bool checkMeans(const VARPS& result, const QsaBackendCheck& check, int width, const std::vector<float>& means,
                       float tolerance = 0.01f) {
    MNNTEST_ASSERT(result.size() == 1 && result[0].get() && check.valid && check.calls > 0);
    const auto actual = result[0]->readMap<float>();
    MNNTEST_ASSERT(actual && result[0]->getInfo()->size == width * means.size());
    for (size_t i = 0; i < means.size(); ++i) {
        for (int c = 0; c < width; ++c) {
            MNNTEST_ASSERT(std::abs(actual[i * width + c] - means[i]) < tolerance);
        }
    }
    return true;
}

class IndexedAttentionTest : public MNNTestCase {
    bool run(int precision) final {
        const int type = MNNTestSuite::get()->pStaus.forwardType;
        if (type != MNN_FORWARD_CPU && type != MNN_FORWARD_METAL && type != MNN_FORWARD_OPENCL &&
            type != MNN_FORWARD_VULKAN && type != MNN_FORWARD_CUDA) {
            MNNTestSuite::get()->skipped++;
            return true;
        }
        QsaBackendCheck check;
        return test(check);
    }
    virtual bool test(QsaBackendCheck& check) = 0;
};

class SparseAttentionStateTest : public MNNTestCase {
    struct Cache {
        static constexpr const char* storageType = "Test.Sparse";
        std::shared_ptr<int> owner;
        int length = 0;
    };

    bool run(int precision) override {
        auto primary = makeSequenceContext();
        auto secondary = makeSequenceContext();
        auto& stream = *primary;
        auto& other = *secondary;
        auto& request = *stream.get<MNN::SequenceStatePolicy>();
        SparseCacheBinding<Cache> index, kv, clone, isolated, remote, local, disabled;
        // Bound executions keep their shared allocation alive without retaining the graph.
        {
            auto owner = std::make_shared<int>(0);
            std::weak_ptr<int> lifetime = owner;
            SparseCacheBinding<Cache> writer, reader;
            {
                StateEntry entry(nullptr);
                writer.bind(&stream, true);
                MNNTEST_ASSERT(writer.bindAttentionState(entry));
                writer->owner = std::move(owner);
                reader.bind(&stream, true);
                MNNTEST_ASSERT(reader.bindAttentionState(entry));
                StepScope scope;
                MNNTEST_ASSERT(request.prepare(scope) == MNN::SequenceStateError::None);
                MNNTEST_ASSERT(scope.beginExecution());
                writer.stage(5);
                MNNTEST_ASSERT(scope.commit());
                MNNTEST_ASSERT(reader.length() == 5 && !lifetime.expired());
            }
            MNNTEST_ASSERT(!lifetime.expired() && reader.length() == 5);
            writer = {};
            MNNTEST_ASSERT(!lifetime.expired());
            reader = {};
            MNNTEST_ASSERT(lifetime.expired());
        }
        StateEntry indexEntry(nullptr), kvEntry(nullptr), otherEntry(nullptr), remoteEntry(nullptr), localEntry(nullptr);
        index.bind(&stream, true);
        kv.bind(&stream, true);
        clone.bind(&stream, true);
        isolated.bind(&other, true);
        remote.bind(&stream, true);
        local.bind(nullptr, true);
        disabled.bind(&stream, false);
        MNNTEST_ASSERT(index.bindAttentionState(indexEntry) && clone.bindAttentionState(indexEntry));
        MNNTEST_ASSERT(kv.bindAttentionState(kvEntry) && isolated.bindAttentionState(otherEntry));
        MNNTEST_ASSERT(remote.bindAttentionState(remoteEntry) && local.bindAttentionState(localEntry));
        local.stage(4);
        disabled.stage(4);
        MNNTEST_ASSERT(local->length == 4 && disabled->length == 0 && disabled.context() == nullptr);
        request.setAppend(12);
        {
            StepScope scope;
            MNNTEST_ASSERT(request.prepare(scope) == MNN::SequenceStateError::None);
            MNNTEST_ASSERT(scope.beginExecution());
            clone.stage(12);
            kv.stage(12);
            MNNTEST_ASSERT(index->length == 0 && kv->length == 0);
            MNNTEST_ASSERT(scope.commit());
        }
        MNNTEST_ASSERT(index->length == 12);
        MNNTEST_ASSERT(kv->length == 12 && isolated->length == 0 && remote->length == 0);

        SparseAttentionStep step;
        for (auto flag : {SequenceStatePolicy::PrefixAction::Load, SequenceStatePolicy::PrefixAction::Save}) {
            request.prefixAction = flag;
            MNNTEST_ASSERT(planSparseAttention(index.context(), index.length(), 1, step) == NOT_SUPPORT);
            MNNTEST_ASSERT(planSparseAttention(disabled.context(), disabled.length(), 1, step) == NO_ERROR);
        }
        request.prefixAction = SequenceStatePolicy::PrefixAction::None;
        // Erase [9, 10) from length 12: prefix [0, 9) stays, [10, 12) shifts to [9, 11).
        request.eraseHistory(9, 10);
        request.setAppend(1);
        MNNTEST_ASSERT(planSparseAttention(index.context(), index.length(), 1, step) == NO_ERROR);
        MNNTEST_ASSERT(step.unchangedPrefixLen == 9 && step.keptLen == 11 && step.reserves.size() == 1);
        MNNTEST_ASSERT(step.committedLen == 12 && step.hasCompaction() && validQSABlocks(step, 3, 4) == 2);
        std::vector<int> moves;
        step.copyRetained([&](int src, int dst, int count) { moves.insert(moves.end(), {src, dst, count}); });
        MNNTEST_ASSERT(moves == std::vector<int>({0, 0, 9, 10, 9, 2}));
        request.erase(10, 5); // out of range
        MNNTEST_ASSERT(planSparseAttention(index.context(), index.length(), 1, step) == INPUT_DATA_ERROR);
        MNNTEST_ASSERT(planSparseAttention(nullptr, INT_MAX, 1, step) == INPUT_DATA_ERROR);

        request.eraseHistory(3, 6);
        request.eraseHistory(7);
        request.setAppend(1);
        MNNTEST_ASSERT(planSparseAttention(index.context(), index.length(), 1, step) == NO_ERROR &&
                       step.keptLen == 7);
        MNNTEST_ASSERT(!step.hasCompaction() && validQSABlocks(step, 3, 4) == 1);
        {
            StepScope scope;
            MNNTEST_ASSERT(request.prepare(scope) == MNN::SequenceStateError::None);
            MNNTEST_ASSERT(scope.beginExecution());
            index.stage(8);
            kv.stage(8);
        }
        MNNTEST_ASSERT(index->length == 0 && kv->length == 0);
        MNNTEST_ASSERT(planSparseAttention(index.context(), index.length(), 1, step) == INPUT_DATA_ERROR);
        request.eraseHistory(3, 6);
        request.eraseHistory();
        MNNTEST_ASSERT(request.totalErased() == request.currentLength && request.totalAppended() == 0);
        MNNTEST_ASSERT(planSparseAttention(index.context(), index.length(), 1, step) == NO_ERROR &&
                       step.resetsHistory());
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(CreateSparseAttentionIndexerParam(builder, SparseAttentionAlgorithm_QSA, true, 4, INT_MAX));
        auto param = flatbuffers::GetRoot<SparseAttentionIndexerParam>(builder.GetBufferPointer());
        MNNTEST_ASSERT(QSAConfig(param).rowStride() == 0);
        return true;
    }
};
MNNTestSuiteRegister(SparseAttentionStateTest, "op/qwen_sparse_attention/state");

class QwenSparseAttentionTest : public IndexedAttentionTest {
protected:
    enum class Mask { Float, Causal, Bidirectional, Integer };

    bool test(QsaBackendCheck& check) override {
        // Validate both directions even when one side has no persistent state.
        MNNTEST_ASSERT(!qsaModule(makeSequenceContext(), true, false));
        MNNTEST_ASSERT(!qsaModule(makeSequenceContext(), false, true));
        for (auto mask : {Mask::Float, Mask::Causal, Mask::Bidirectional, Mask::Integer}) {
            MNNTEST_ASSERT(runCase(check, mask, false));
            MNNTEST_ASSERT(runCase(check, mask, true));
        }
        return runCase(check, Mask::Causal, true, true);
    }

    bool runCase(QsaBackendCheck& check, Mask mask, bool cache, bool scoped = false,
                 std::shared_ptr<Executor::RuntimeManager> runtime = nullptr) {
        const bool bidirectional = mask == Mask::Bidirectional;
        const bool sentinel = bidirectional || mask == Mask::Causal;
        const bool integerMask = mask == Mask::Integer;
        auto context = makeSequenceContext();
        auto& meta = *context->get<MNN::SequenceStatePolicy>();
        auto module = qsaModule(context, cache, cache, 4, IndexSource::QSA, false, runtime);
        MNNTEST_ASSERT(module != nullptr);
        std::vector<int> history;
        int serial = 0;
        QsaShape shape{2, 1, 37, 1, 10, 6};
        VARPS inputs;
        auto run = [&](int length) {
            if (!cache) {
                history.clear();
            }
            const int retained = static_cast<int>(history.size());
            const int total = retained + length;
            const bool first = serial == 0;
            VARP maskInput = sentinel ? (bidirectional ? filled({1}) : filled({}))
                                      : _Input({1, 1, length, total}, NCHW,
                                               integerMask ? halide_type_of<int>() : halide_type_of<float>());
            inputs = shape.inputs(length, maskInput);
            auto values = inputs[2]->writeMap<float>();
            for (int token = 0; token < length; ++token) {
                history.push_back(++serial % 17);
                std::fill_n(values + token * shape.dim, shape.dim, float(history.back()));
            }
            auto intMask = integerMask ? maskInput->writeMap<int>() : nullptr;
            auto floatMask = mask == Mask::Float ? maskInput->writeMap<float>() : nullptr;
            std::vector<float> expected(length);
            for (int query = 0; query < length; ++query) {
                std::vector<int> visible;
                for (int key = 0; key < total; ++key) {
                    bool keep = bidirectional || key <= retained + query;
                    if (!sentinel) {
                        keep = keep && key % 7 != 1 && !(first && query == 0);
                        if (integerMask) {
                            intMask[query * total + key] = keep;
                        } else {
                            floatMask[query * total + key] = keep ? 0.f : -10000.f;
                        }
                    }
                    if (keep) {
                        visible.push_back(history[key]);
                    }
                }
                // Tied scores retain the first block and any incomplete tail.
                if (visible.size() >= 8) {
                    visible.erase(visible.begin() + 4, visible.end() - visible.size() % 4);
                }
                const float sum = std::accumulate(visible.begin(), visible.end(), 0.f);
                expected[query] = visible.empty() ? 0.f : sum / visible.size();
            }
            meta.setAppend(length);
            if (scoped || meta.needsRebuild) {
                StepScope scope;
                MNNTEST_ASSERT(meta.prepare(scope) == MNN::SequenceStateError::None);
                MNNTEST_ASSERT(scope.beginExecution());
                MNNTEST_ASSERT(checkMeans(module->onForward(inputs), check, shape.heads * shape.dim, expected, 0.025f));
                return scope.commit();
            }
            MNNTEST_ASSERT(checkMeans(module->onForward(inputs), check, shape.heads * shape.dim, expected, 0.025f));
            if (cache) {
                meta.sync();
            }
            return true;
        };
        MNNTEST_ASSERT(run(3) && run(1));
        if (!cache) {
            MNNTEST_ASSERT(run(4));
            shape = {2, 1, 33, 1, 12, 8};
            return run(257);
        }
        // A second model on the same runtime must not retarget the first model's clone.
        std::shared_ptr<Module> draft;
        std::shared_ptr<ModuleContext> draftContext;
        if (scoped) {
            StepScope targetStep;
            MNNTEST_ASSERT(meta.prepare(targetStep) == MNN::SequenceStateError::None);
            MNNTEST_ASSERT(meta.busy());
            draftContext = makeSequenceContext();
            draft = qsaModule(draftContext, true, true, 4, IndexSource::QSA, false, module->getInfo()->runTimeManager);
            MNNTEST_ASSERT(draft && draftContext->sessions.size() == 1);
            MNNTEST_ASSERT(moduleContext(draft) == draftContext.get() && moduleContext(draft) != moduleContext(module));
            draftContext->get<MNN::SequenceStatePolicy>()->setAppend(1);
            StepScope draftStep;
            MNNTEST_ASSERT(draftContext->get<MNN::SequenceStatePolicy>()->prepare(draftStep) == MNN::SequenceStateError::None);
            MNNTEST_ASSERT(draftStep.beginExecution());
            MNNTEST_ASSERT(checkMeans(draft->onForward(inputs), check, shape.heads * shape.dim, {float(history.back())}, 0.025f));
            MNNTEST_ASSERT(draftStep.commit() && meta.busy() && meta.currentLength == int(history.size()));
        }
        module.reset(Module::clone(module.get()));
        MNNTEST_ASSERT(module && run(4));
        if (scoped) {
            MNNTEST_ASSERT(moduleContext(module) == context.get() && draftContext->get<MNN::SequenceStatePolicy>()->currentLength == 1);
            MNNTEST_ASSERT(context->sessions.size() == 1);
            auto table = context->sessions.front().lock();
            MNNTEST_ASSERT(table && table->entries.size() == 2);
            table.reset();
            module.reset();
            MNNTEST_ASSERT(context->sessions.front().expired());
            std::weak_ptr<ModuleContext> released = context;
            context.reset();
            MNNTEST_ASSERT(released.expired());
            MNNTEST_ASSERT(draftContext->sessions.size() == 1 && !draftContext->sessions.front().expired());
            draft.reset();
            return draftContext->sessions.front().expired();
        }
        MNNTEST_ASSERT(run(1));

        meta.eraseHistory(history.size() - 3);
        history.resize(history.size() - 3);
        MNNTEST_ASSERT(run(2));
        meta.eraseHistory(history.size() - 2, history.size() - 1);
        history.erase(history.end() - 2);
        MNNTEST_ASSERT(run(1));
        const int calls = check.calls;
        if (mask == Mask::Causal) {
            // An interrupted compaction must invalidate both caches.
            meta.eraseHistory(1, 3);
            meta.setAppend(1);
            {
                StepScope scope;
                MNNTEST_ASSERT(meta.prepare(scope) == MNN::SequenceStateError::None);
                MNNTEST_ASSERT(meta.busy() && !meta.executing());
                MNNTEST_ASSERT(!scope.commit());
                {
                    StepScope nested;
                    MNNTEST_ASSERT(meta.prepare(nested) == SequenceStateError::TransactionActive);
                }
                MNNTEST_ASSERT(scope.beginExecution() && !scope.beginExecution());
                MNNTEST_ASSERT(meta.executing() == &scope);
                check.stopAfterIndexer = true;
                MNNTEST_ASSERT(module->onForward(inputs).empty());
                check.stopAfterIndexer = false;
            }
            MNNTEST_ASSERT(check.calls == calls + 1 && static_cast<size_t>(meta.currentLength) == history.size());
            MNNTEST_ASSERT(!meta.busy() && meta.needsRebuild);
            MNNTEST_ASSERT(module->onForward(inputs).empty());
        } else if (bidirectional) {
            meta.setAppend(1);
            check.skipAttention = true;
            MNNTEST_ASSERT(!module->onForward(inputs).empty());
            check.skipAttention = false;
            MNNTEST_ASSERT(check.calls == calls + 2);
        }

        // Reset the layout, grow past the initial capacity, then roll back after fixed resize.
        meta.eraseHistory();
        history.clear();
        shape = {2, 1, 33, 1, 12, 8};
        MNNTEST_ASSERT(run(5) && run(1) && run(257));
        module.reset(Module::clone(module.get()));
        MNNTEST_ASSERT(module != nullptr);
        if (sentinel) {
            module->traceOrOptimize(Interpreter::Session_Resize_Check);
        }
        MNNTEST_ASSERT(run(1) && run(1));
        if (sentinel) {
            module->traceOrOptimize(Interpreter::Session_Resize_Fix);
        }
        MNNTEST_ASSERT(run(1));
        meta.eraseHistory(history.size() - 3);
        history.resize(history.size() - 3);
        return run(1) && run(1);
    }
};
MNNTestSuiteRegister(QwenSparseAttentionTest, "op/qwen_sparse_attention/cache");

#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
class SparseAttentionFp8FallbackTest : public QwenSparseAttentionTest {
    bool test(QsaBackendCheck& check) override {
        auto runtime = qsaRuntime();
        runtime->setHint(Interpreter::ATTENTION_OPTION, 15);
        return runCase(check, Mask::Causal, true, false, runtime);
    }
};
MNNTestSuiteRegister(SparseAttentionFp8FallbackTest, "metal/fp8/sparse_attention");
#endif

// With zero Q/K, each output is the mean of the selected complete blocks and the partial tail.
enum class Scores { Tied, Increasing, Rollback };

static bool checkSelection(QsaBackendCheck& check, const QsaShape& shape, int length, int budget, Scores scores) {
    auto context = makeSequenceContext();
    auto& meta = *context->get<MNN::SequenceStatePolicy>();
    auto module = qsaModule(context, true, true, budget);
    MNNTEST_ASSERT(module != nullptr);
    const bool rollback = scores == Scores::Rollback;
    const int stride = shape.kvHeads * shape.dim;
    const int group = shape.heads / shape.kvHeads;
    constexpr int decodeSteps = 5;
    std::vector<float> prefix((length + decodeSteps + 1) * stride, 0.f);
    auto run = [&](int n, int remove, bool replace) {
        const int offset = meta.currentLength - remove;
        meta.setEraseTail(remove);
        meta.setAppend(n);
        auto inputs = shape.inputs(n, filled({}));
        auto v = inputs[2]->writeMap<float>();
        auto query = inputs[3]->writeMap<float>();
        auto key = inputs[4]->writeMap<float>();
        for (int i = 0; i < n; ++i) {
            const int token = offset + i;
            for (int j = 0; j < stride; ++j) {
                const float value = rollback ? (token + 1) * 0.05f + j * 0.001f
                                             : ((token * 7 + j / shape.dim * 3 + j % shape.dim) % 17 - 8) * 0.02f;
                v[i * stride + j] = value;
                prefix[(token + 1) * stride + j] = prefix[token * stride + j] + value;
            }
            if (scores != Scores::Tied) {
                // The constant channel keeps RMSNorm from saturating the score.
                key[i * shape.indexDim] = (replace ? -1.f : 1.f) * (token / 4) * 1e-4f;
                key[i * shape.indexDim + 1] = 1.f;
                for (int h = 0; h < shape.indexHeads; ++h) {
                    query[(i * shape.indexHeads + h) * shape.indexDim] = 1.f;
                }
            }
        }
        auto result = module->onForward(inputs);
        MNNTEST_ASSERT(result.size() == 1 && result[0].get() && check.valid && check.calls > 0);
        const auto actual = result[0]->readMap<float>();
        MNNTEST_ASSERT(actual && result[0]->getInfo()->size == n * shape.heads * shape.dim);
        for (int i = 0; i < n; ++i) {
            const int count = offset + i + 1;
            const int complete = count - count % 4;
            const int selected = std::min(complete, budget);
            // Ties keep the earliest blocks. After replacement, block 2 must beat the stale block 3.
            const int start = replace ? 8 : (scores == Scores::Tied ? 0 : complete - selected);
            const int kept = selected + count - complete;
            for (int h = 0; h < shape.heads; ++h) {
                const auto sums = prefix.data() + (h / group) * shape.dim;
                for (int c = 0; c < shape.dim; ++c) {
                    const float blocks = sums[(start + selected) * stride + c] - sums[start * stride + c];
                    const float tail = sums[count * stride + c] - sums[complete * stride + c];
                    const float got = actual[(i * shape.heads + h) * shape.dim + c];
                    MNNTEST_ASSERT(std::abs(got - (blocks + tail) / kept) < (rollback ? 0.01f : 0.002f));
                }
            }
        }
        meta.sync();
        return true;
    };
    MNNTEST_ASSERT(run(length, 0, false));
    if (rollback) {
        return run(4, 4, true) && run(1, 0, true);
    }
    for (int i = 0; i < decodeSteps; ++i) {
        MNNTEST_ASSERT(run(1, 0, false));
    }
    return true;
}

class QwenSparseAttentionLongTest : public IndexedAttentionTest {
    bool test(QsaBackendCheck& check) override {
        const QsaShape shape{16, 2, 256, 4, 128, 64};
        for (auto scores : {Scores::Tied, Scores::Increasing}) {
            MNNTEST_ASSERT(checkSelection(check, shape, 67, 64, scores));
            MNNTEST_ASSERT(checkSelection(check, shape, 4224, 2048, scores));
        }
        return true;
    }
};
MNNTestSuiteRegister(QwenSparseAttentionLongTest, "op/qwen_sparse_attention/long");

class QwenSparseAttentionRollbackTest : public IndexedAttentionTest {
    bool test(QsaBackendCheck& check) override {
        return checkSelection(check, {2, 1, 8, 1, 8, 4}, 16, 4, Scores::Rollback);
    }
};
MNNTestSuiteRegister(QwenSparseAttentionRollbackTest, "op/qwen_sparse_attention/rollback");

class QwenSparseAttentionExplicitShortPrefillTest : public IndexedAttentionTest {
    bool test(QsaBackendCheck& check) override {
        return checkRows(check, 3) && checkRows(check, 18) && checkWindow(check, false) && checkWindow(check, true) &&
               checkWindow(check, false, false);
    }

    static VARPS inputs(int length, int heads, int offset = 0) {
        auto v = filled({1, length, 1, 32});
        auto values = v->writeMap<float>();
        for (int i = 0; i < length; ++i) {
            std::fill_n(values + i * 32, 32, float(offset + i + 1));
        }
        return {filled({1, length, heads, 32}), filled({1, length, 1, 32}), v, filled({})};
    }

    bool checkWindow(QsaBackendCheck& check, bool sink, bool withMeta = true) {
        constexpr int window = 3, heads = 5;
        auto context = makeSequenceContext();
        auto& meta = *context->get<MNN::SequenceStatePolicy>();
        check.allowSinkFallback = sink;
        auto module = qsaModule(withMeta ? context : nullptr, true, true, window, IndexSource::Window, sink);
        MNNTEST_ASSERT(module != nullptr);
        auto run = [&](int length, int remove) {
            meta.setEraseTail(remove);
            meta.setAppend(length);
            const int retained = meta.currentLength - remove;
            auto args = inputs(length, heads, retained);
            if (sink) {
                args.push_back(_Const(0.f, {heads}, NCHW));
            }
            std::vector<float> means(length);
            for (int i = 0; i < length; ++i) {
                const int end = retained + i + 1;
                const int count = std::min(window, end);
                means[i] = (end - 0.5f * (count - 1)) * count / (count + int(sink));
            }
            MNNTEST_ASSERT(checkMeans(module->onForward(args), check, heads * 32, means) && check.calls >= 2);
            meta.sync();
            return true;
        };
        MNNTEST_ASSERT(run(6, 0));
        if (!withMeta) {
            // Without a policy the clone must retain both the indexer's cursor and the KV buffers.
            module.reset(Module::clone(module.get()));
            MNNTEST_ASSERT(module != nullptr);
        }
        MNNTEST_ASSERT(run(1, 0) && run(2, withMeta ? 4 : 0));
        module->traceOrOptimize(Interpreter::Session_Resize_Check);
        MNNTEST_ASSERT(run(1, 0) && run(1, 0));
        module->traceOrOptimize(Interpreter::Session_Resize_Fix);
        return run(1, 0) && run(1, withMeta ? 2 : 0) && run(1, 0);
    }

    bool checkRows(QsaBackendCheck& check, int rowStride) {
        constexpr int length = 17, heads = 2;
        auto context = makeSequenceContext();
        auto module = qsaModule(context, false, false, 0, IndexSource::Explicit);
        MNNTEST_ASSERT(module != nullptr);
        auto args = inputs(length, heads);
        auto indices = _Input({1, length, rowStride}, NCHW, halide_type_of<int>());
        args.push_back(indices);
        int* rows = indices->writeMap<int>();
        std::fill_n(rows, length * rowStride, 0);
        rows[0] = 1;
        rows[1] = length - 1;
        rows[2 * rowStride] = -1;
        rows[3 * rowStride] = 2;
        rows[3 * rowStride + 1] = 2;
        rows[3 * rowStride + 2] = 0;

        // Supply a sliding window directly, without an indexer. Zero Q/K give a uniform mean.
        std::vector<float> expected = {float(length), 0.0f, 2.0f, 2.0f};
        for (int q = 4; q < length; ++q) {
            int* row = rows + q * rowStride;
            row[0] = std::min(q + 1, rowStride - 1);
            for (int i = 0; i < row[0]; ++i) {
                row[i + 1] = q + 1 - row[0] + i;
            }
            expected.push_back(q + 1 - 0.5f * (row[0] - 1));
        }
        return checkMeans(module->onForward(args), check, heads * 32, expected);
    }
};
MNNTestSuiteRegister(QwenSparseAttentionExplicitShortPrefillTest, "op/qwen_sparse_attention/explicit_short_prefill");
} // namespace
#endif
