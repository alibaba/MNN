//
//  PromptCacheTest.cpp
//  MNN
//
//  Tests for prompt cache utilities.
//

#include "core/Session.hpp"
#include "core/StatePolicies.hpp"
#include <MNN/MNNDefine.h>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "MNNTestSuite.h"
#include "core/MNNFileUtils.h"
#include "prompt_cache_utils.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

using MNN::Transformer::stripThinkBlocks;

class PromptCacheStripThinkTest : public MNNTestCase {
public:
    virtual ~PromptCacheStripThinkTest() = default;
    virtual bool run(int precision) {
        // Test 1: basic strip
        {
            std::string text = "Hello <think>reasoning here</think> world";
            stripThinkBlocks(text);
            MNNTEST_ASSERT(text == "Hello  world");
        }
        // Test 2: multiple blocks
        {
            std::string text = "<think>a</think>mid<think>b</think>end";
            stripThinkBlocks(text);
            MNNTEST_ASSERT(text == "midend");
        }
        // Test 3: no tags
        {
            std::string text = "no tags here";
            stripThinkBlocks(text);
            MNNTEST_ASSERT(text == "no tags here");
        }
        // Test 4: trailing newlines after </think>
        {
            std::string text = "before<think>x</think>\n\nafter";
            stripThinkBlocks(text);
            MNNTEST_ASSERT(text == "beforeafter");
        }
        // Test 5: unclosed <think> (no </think>)
        {
            std::string text = "before<think>unclosed";
            stripThinkBlocks(text);
            MNNTEST_ASSERT(text == "before<think>unclosed");
        }
        // Test 6: empty string
        {
            std::string text = "";
            stripThinkBlocks(text);
            MNNTEST_ASSERT(text == "");
        }
        // Test 7: trailing \r\n mix
        {
            std::string text = "a<think>b</think>\r\nc";
            stripThinkBlocks(text);
            MNNTEST_ASSERT(text == "ac");
        }
        return true;
    }
};
MNNTestSuiteRegister(PromptCacheStripThinkTest, "op/prompt_cache");

class EditedPromptCacheTest : public MNNTestCase {
public:
    bool run(int precision) override {
        using MNN::Transformer::matchPromptPrefix;
        using MNN::Transformer::queueHistoryEdit;
        using MNN::Transformer::historyReplayPrefix;
        using MNN::Transformer::hasRawErase;
        MNN::SequenceStatePolicy meta;
        meta.currentLength = 5;
        const std::vector<int> history = {1, 2, 3, 4, 5, 99}; // 99 was sampled but has no KV entry.
        MNNTEST_ASSERT(matchPromptPrefix(history, {1, 2, 3, 4, 5, 99, 6}, meta) == 5);
        MNNTEST_ASSERT(matchPromptPrefix(history, {1, 2, 3, 4, 5, 6}, meta) == 5);
        MNNTEST_ASSERT(matchPromptPrefix(history, {1, 2, 3, 4, 7, 6}, meta) == 0);
        meta.erase(1, 2); // Eagle may retain the same rows without editing the transcript.
        MNNTEST_ASSERT(!meta.hasHistoryEdit());
        MNNTEST_ASSERT(matchPromptPrefix(history, {1, 4, 5}, meta) == 0);
        queueHistoryEdit(meta, 1, 3);
        MNNTEST_ASSERT(matchPromptPrefix(history, {1, 4, 5, 99, 6}, meta) == 1);
        MNNTEST_ASSERT(matchPromptPrefix(history, {1, 2, 3, 4, 5, 6}, meta) == 1);
        MNNTEST_ASSERT(matchPromptPrefix(history, {2, 4, 5, 6}, meta) == 0);
        MNNTEST_ASSERT(matchPromptPrefix(history, {1, 4, 5}, meta) == 1);
        MNNTEST_ASSERT(matchPromptPrefix(history, {1}, meta) == 0);
        MNNTEST_ASSERT(matchPromptPrefix({1, 2}, {1, 4, 5, 6}, meta) == 0);
        queueHistoryEdit(meta, 2, 5);
        MNNTEST_ASSERT(matchPromptPrefix(history, {1, 2, 7}, meta) == 2);
        MNN::SequenceStatePolicy::Step step;
        MNNTEST_ASSERT(meta.analyze(step) == MNN::SequenceStateError::None);
        MNNTEST_ASSERT(historyReplayPrefix(step, false) == 2);
        MNNTEST_ASSERT(historyReplayPrefix(step, true) == 1);
        queueHistoryEdit(meta, 0, 3);
        MNNTEST_ASSERT(matchPromptPrefix(history, {4, 5, 7}, meta) == 0);
        meta.currentLength = 8;
        meta.setEraseTail(3);
        meta.setAppend(1);
        MNNTEST_ASSERT(hasRawErase(meta));
        meta.setEraseTail(0); // Cancelling the edit leaves only the append.
        MNNTEST_ASSERT(!hasRawErase(meta));
        meta.setAppend(0);
        meta.setEraseTail(3, MNN::SequenceStatePolicy::EraseReason::VerifiedSpeculativeTail);
        MNNTEST_ASSERT(!hasRawErase(meta));
        MNNTEST_ASSERT(!meta.hasHistoryEdit());
        MNNTEST_ASSERT(matchPromptPrefix(history, {1, 2, 3, 4, 5, 99, 6}, meta) == 5);
        MNNTEST_ASSERT(matchPromptPrefix(history, {1, 2, 3, 4, 7, 99, 6}, meta) == 0);
        queueHistoryEdit(meta, 1, 3);
        MNNTEST_ASSERT(meta.analyze(step) == MNN::SequenceStateError::None);
        MNNTEST_ASSERT(step.unchangedPrefixLen == 1 && step.reserves.size() == 1);
        MNNTEST_ASSERT(historyReplayPrefix(step, true) == 1);
        MNNTEST_ASSERT(step.reserves[0].srcBegin == 3 && step.reserves[0].length == 2);
        MNNTEST_ASSERT(matchPromptPrefix(history, {1, 4, 5}, meta) == 1);
        queueHistoryEdit(meta, step.unchangedPrefixLen);
        meta.setAppend(3); // Re-prefill [4, 5] plus one new token.
        MNNTEST_ASSERT(meta.analyze(step) == MNN::SequenceStateError::None);
        MNNTEST_ASSERT(meta.hasHistoryEdit() && !step.hasCompaction() && step.keptLen == 1);
        meta.commit(step);
        MNNTEST_ASSERT(!meta.hasHistoryEdit() && meta.currentLength == 4);
        queueHistoryEdit(meta, 0, 4);
        MNNTEST_ASSERT(matchPromptPrefix(history, {1, 2, 3, 4, 5, 6}, meta) == 0);
        return true;
    }
};
MNNTestSuiteRegister(EditedPromptCacheTest, "op/prompt_cache/edited_prefix");

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
class SessionStateCloneTest : public MNNTestCase {
public:
    bool run(int precision) override {
        using namespace MNN;
        Backend::Info info;
        RuntimeInfo runtimes;
        runtimes.second.reset(MNNGetExtraRuntimeCreator(MNN_FORWARD_CPU)->onCreate(info));
        runtimes.first[MNN_FORWARD_CPU] = runtimes.second;
        flatbuffers::FlatBufferBuilder fb;
        auto attnType = fb.CreateString("short_conv");
        LinearAttentionParamBuilder paramBuilder(fb);
        paramBuilder.add_attn_type(attnType);
        paramBuilder.add_num_k_heads(1);
        paramBuilder.add_num_v_heads(1);
        paramBuilder.add_head_k_dim(8);
        paramBuilder.add_head_v_dim(8);
        auto param = paramBuilder.Finish();
        OpBuilder opBuilder(fb);
        opBuilder.add_type(OpType_LinearAttention);
        opBuilder.add_main_type(OpParameter_LinearAttentionParam);
        opBuilder.add_main(param.Union());
        fb.Finish(opBuilder.Finish());

        auto context = makeSequenceContext();
        Schedule::ScheduleInfo schedule{};
        schedule.pipelines.resize(1);
        auto& pipe = schedule.pipelines.front();
        pipe.ops.resize(1);
        pipe.ops.front().op = flatbuffers::GetRoot<Op>(fb.GetBufferPointer());
        Session::createPipelineBackend(pipe.backend, runtimes, context);
        Schedule::SharedConstResource constants;
        Session source(std::move(schedule), Session::ModeGroup{}, RuntimeInfo(runtimes));
#ifndef MNN_SUPPORT_TRANSFORMER_FUSE
        // LinearAttention has no registered state descriptor in this build.
        MNNTEST_ASSERT(source.valid() && context->sessions.empty());
        auto independent = makeSequenceContext();
        std::unique_ptr<Session> child(source.clone(RuntimeInfo(runtimes), constants, independent));
        MNNTEST_ASSERT(child && child->valid() && independent->sessions.empty());
#else
        MNNTEST_ASSERT(source.valid() && context->sessions.size() == 1);
        auto original = context->sessions.front().lock();
        MNNTEST_ASSERT(original && original->entries.size() == 1);
        auto independent = makeSequenceContext();
        for (int i = 0; i < 2; ++i) {
            std::unique_ptr<Session> child(source.clone(RuntimeInfo(runtimes), constants, independent));
            MNNTEST_ASSERT(child->valid() && independent->sessions.size() == 1);
            auto state = independent->sessions.front().lock();
            MNNTEST_ASSERT(state && state != original && state->entries.size() == 1);
            auto& entry = state->entries.front();
            MNNTEST_ASSERT(entry.data() && entry.data() != original->entries.front().data());
            std::weak_ptr<Backend> backend = child->getPipelineInfo(0).backend.primary;
            MNNTEST_ASSERT(entry.backend() == backend.lock().get());
            std::unique_ptr<Session> clone(child->clone(RuntimeInfo(runtimes), constants));
            MNNTEST_ASSERT(clone->valid() && independent->sessions.size() == 1);
            state.reset();
            child.reset();
            MNNTEST_ASSERT(!independent->sessions.front().expired() && !backend.expired());
            clone.reset();
            MNNTEST_ASSERT(independent->sessions.front().expired() && backend.expired());
            MNNTEST_ASSERT(original->entries.front().storageCount() == 1);
        }
#endif
        return true;
    }
};
MNNTestSuiteRegister(SessionStateCloneTest, "op/prompt_cache/session_clone");
#endif

class AttentionStatePolicyTest : public MNNTestCase {
    struct OtherOps : MNN::StateEntry::Ops {
        static constexpr const char* opsType = "Test.OtherOps";
        OtherOps() : Ops(opsType, 1) {}
    };
    struct OtherStorage {
        static constexpr const char* storageType = "Test.Other";
    };

public:
    bool run(int precision) override {
        using namespace MNN;
        ModuleContext context;
        MNNTEST_ASSERT(!context.get<SequenceStatePolicy>());
        auto& recurrent = *context.add(std::make_shared<RecurrentStatePolicy>());
        MNNTEST_ASSERT(!context.add(std::make_shared<RecurrentStatePolicy>()));
        MNNTEST_ASSERT(context.get<RecurrentStatePolicy>() == &recurrent);
        // A non-sequence participant can commit or abort without installing a KV policy.
        int result = 0;
        for (bool ready : {false, true}) {
            MNNTEST_ASSERT(result == (ready ? -1 : 0));
            result = 0;
            StepScope scope;
            MNNTEST_ASSERT(scope.beginExecution());
            // A failed readiness check is terminal even if a retry would succeed.
            scope.stage([&result](bool publish) { result = publish ? 1 : -1; }, [ready]() mutable {
                bool accepted = ready;
                ready = true;
                return accepted;
            });
            MNNTEST_ASSERT(scope.commit() == ready);
            MNNTEST_ASSERT(!scope.commit());
            MNNTEST_ASSERT(result == (ready ? 1 : 0));
        }
        MNNTEST_ASSERT(result == 1);
        // A readiness callback can report failure through the scope even when it returns true.
        {
            StepScope scope;
            MNNTEST_ASSERT(scope.beginExecution());
            scope.stage([&result](bool publish) { result = publish ? 1 : -1; }, [&scope] {
                scope.fail();
                return true;
            });
            MNNTEST_ASSERT(!scope.commit());
        }
        MNNTEST_ASSERT(result == -1);
        // A dense writer may already have staged an append when a recurrent writer rejects an edit.
        auto& sequence = *context.add(std::make_shared<SequenceStatePolicy>());
        sequence.currentLength = 8;
        sequence.erase(3, 2);
        sequence.append(1);
        int published = 8;
        {
            StepScope scope;
            MNNTEST_ASSERT(sequence.prepare(scope) == MNN::SequenceStateError::None);
            SequenceStatePolicy::Step scratch;
            MNNTEST_ASSERT(sequence.resolveStep(scratch) == &sequence.step());
            MNNTEST_ASSERT(scope.beginExecution() && sequence.step().hasCompaction());
            SequenceStatePolicy::stageInt(&sequence, published, int(sequence.step().committedLen));
            RecurrentStatePolicy::Step next;
            MNNTEST_ASSERT(recurrent.resolve(sequence, false, 5, next) == NOT_SUPPORT);
            MNNTEST_ASSERT(!scope.commit());
        }
        MNNTEST_ASSERT(published == 8 && sequence.currentLength == 8 && sequence.needsRebuild);
        MNNTEST_ASSERT(!sequence.busy());
        sequence.eraseHistory();
        sequence.append(4);
        {
            StepScope scope;
            MNNTEST_ASSERT(sequence.prepare(scope) == MNN::SequenceStateError::None);
            RecurrentStatePolicy::Step next;
            MNNTEST_ASSERT(scope.beginExecution());
            MNNTEST_ASSERT(recurrent.resolve(sequence, false, 5, next) == NO_ERROR && next.reset && !next.commitLen);
            MNNTEST_ASSERT(scope.commit() && sequence.currentLength == 4 && !sequence.needsRebuild);
        }
        // A partially accepted verification block advances both writers together.
        sequence.setEraseTail(1);
        sequence.append(2);
        recurrent.verifyLength = 2;
        {
            StepScope scope;
            MNNTEST_ASSERT(sequence.prepare(scope) == MNN::SequenceStateError::None);
            RecurrentStatePolicy::Step next;
            MNNTEST_ASSERT(scope.beginExecution());
            SequenceStatePolicy::stageInt(&sequence, published, int(sequence.step().committedLen));
            MNNTEST_ASSERT(recurrent.resolve(sequence, false, 3, next) == NO_ERROR);
            MNNTEST_ASSERT(!next.reset && next.commitLen == 2 && next.verifyLength == 2);
            MNNTEST_ASSERT(scope.commit() && published == 5 && sequence.currentLength == 5);
        }
        recurrent.verifyLength = 0;

        auto table = std::make_shared<SessionState>();
        auto owner = std::make_shared<int>(0);
        std::weak_ptr<int> lifetime = owner;
        table->entries.emplace_back(std::shared_ptr<Backend>(owner, nullptr));
        owner.reset();
        std::shared_ptr<SparsePositionState> writer, reader;
        auto unexpected = +[](Backend*) { return std::shared_ptr<SparsePositionState>(); };
        static const AttentionStateOps ops(nullptr, nullptr, true, [](void* data, int length) {
            static_cast<SparsePositionState*>(data)->length = length;
            return true;
        });
        auto& entry = table->entries.front();
        MNNTEST_ASSERT(entry.storageCount() == 1 && entry.acquireStorage(writer, &ops));
        writer->length = 42;
        MNNTEST_ASSERT(entry.acquireStorage(reader, unexpected, &ops));
        MNNTEST_ASSERT(writer == reader && reader->length == 42);
        static const OtherOps otherOps;
        MNNTEST_ASSERT(!entry.operations<OtherOps>() && !entry.acquireStorage(reader, &otherOps));
        {
            StateEntry independent(nullptr);
            auto handle = writer;
            MNNTEST_ASSERT(!independent.acquireStorage(handle, unexpected) && handle == writer);
            MNNTEST_ASSERT(independent.acquireStorage(handle) && handle != writer && handle->length == 0);
        }
        std::shared_ptr<OtherStorage> wrongType;
        MNNTEST_ASSERT(!entry.acquireStorage(wrongType, &ops));
        // Switching instances must not alias the old allocation.
        auto other = writer;
        MNNTEST_ASSERT(!entry.acquireStorage(other, unexpected, &ops, 1));
        MNNTEST_ASSERT(!entry.acquireStorage(other, &ops, 2));
        MNNTEST_ASSERT(!entry.acquireStorage(wrongType, &ops, 1));
        MNNTEST_ASSERT(other == writer && entry.storageCount() == 1 && !entry.data(1));
        MNNTEST_ASSERT(entry.acquireStorage(other, &ops, 1));
        other->length = 7;
        MNNTEST_ASSERT(entry.storageCount() == 2 && entry.data() == writer.get() && entry.data(1) == other.get());
        MNNTEST_ASSERT(entry.acquireStorage(reader, unexpected, &ops, 1) && reader == other);
        MNNTEST_ASSERT(entry.acquireStorage(reader, unexpected, &ops, 0) && reader == writer && reader->length == 42);
        context.sessions.emplace_back(table);
        MNNTEST_ASSERT(Transformer::LlmAttentionState::rewindSparse(context, 3));
        MNNTEST_ASSERT(other->length == 7 && writer->length == 3);
        std::weak_ptr<SparsePositionState> otherLifetime = other;
        other.reset();
        Transformer::LlmAttentionState states;
        states.model.supported = true;
        states.model.recurrentWriters = 1;
        MNNTEST_ASSERT(states.needsReplayOnErase());
        MNNTEST_ASSERT(!states.canVerify(context, false) && states.canVerify(context, true));
        states.model.hasShortConv = true;
        MNNTEST_ASSERT(!states.canVerify(context, true));
        states.model.hasShortConv = false;
        table.reset();
        MNNTEST_ASSERT(otherLifetime.expired());
        MNNTEST_ASSERT(!states.canVerify(context, true) && !lifetime.expired());
        writer.reset();
        MNNTEST_ASSERT(!lifetime.expired());
        reader.reset();
        MNNTEST_ASSERT(lifetime.expired());
        return true;
    }
};
MNNTestSuiteRegister(AttentionStatePolicyTest, "op/prompt_cache_state_policy");

#if defined(__unix__) || defined(__APPLE__)
namespace {

class PromptCacheFilesFixture {
public:
    PromptCacheFilesFixture() {
        const char* tmp = std::getenv("TMPDIR");
#ifdef __ANDROID__
        const char* fallback = "/data/local/tmp";
#else
        const char* fallback = "/tmp";
#endif
        const auto pattern = MNNFilePathConcat(tmp && tmp[0] == '/' ? tmp : fallback, "mnn_prompt_cache_XXXXXX");
        std::vector<char> buffer(pattern.begin(), pattern.end());
        buffer.push_back('\0');
        if (::mkdtemp(buffer.data()) != nullptr) {
            mDirectory = buffer.data();
        }
    }

    ~PromptCacheFilesFixture() {
        if (mDirectory.empty()) {
            return;
        }
        // Remove only files created by this fixture, even on an assertion failure.
        for (const auto& file : mFiles) {
            if (MNNFileExist(file.c_str()) && MNNRemoveFile(file.c_str()) != MNN::NO_ERROR) {
                MNN_ERROR("PromptCacheFiles: cannot remove %s\n", file.c_str());
            }
        }
        if (::rmdir(mDirectory.c_str()) != 0) {
            MNN_ERROR("PromptCacheFiles: cannot remove directory %s\n", mDirectory.c_str());
        }
    }

    bool ready() const {
        return !mDirectory.empty();
    }

    bool write(const std::string& name, const void* data, size_t size) {
        if (!ready()) {
            return false;
        }
        const auto filePath = path(name);
        auto file = std::fopen(filePath.c_str(), "wb");
        if (file == nullptr) {
            return false;
        }
        mFiles.insert(filePath);
        const bool written = size == 0 || std::fwrite(data, 1, size, file) == size;
        const bool closed = std::fclose(file) == 0;
        return written && closed;
    }

    bool writeData(const std::string& name, size_t size) {
        const std::vector<unsigned char> bytes(size, 0x5a);
        return write(name, bytes.data(), bytes.size());
    }

    bool remove(const std::string& name) {
        return MNNRemoveFile(path(name).c_str()) == MNN::NO_ERROR;
    }

    bool writeModel(const MNN::NetT& net) {
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(MNN::Net::Pack(builder, &net));
        flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
        MNNTEST_ASSERT(MNN::VerifyNetBuffer(verifier));
        return write("model.mnn", builder.GetBufferPointer(), builder.GetSize());
    }

    bool publish(const std::vector<bool>& values) {
        std::vector<std::string> markers;
        if (!MNN::Transformer::validatePrefixCacheFiles(path("prefix"), values, &markers)) {
            return false;
        }
        mFiles.insert(markers.begin(), markers.end());
        return MNN::Transformer::publishPrefixMarkers(markers);
    }

    bool valid(int layerCount = 3, bool* graphValid = nullptr) const {
        MNN::Transformer::LlmAttentionState states;
        const bool valid = states.model.load(path("model.mnn")) && states.supportsPrefix(layerCount);
        if (graphValid) {
            *graphValid = valid;
        }
        return valid && MNN::Transformer::validatePrefixCacheFiles(path("prefix"), states.model.requiresValueFile);
    }

private:
    std::string path(const std::string& name) const {
        return MNNFilePathConcat(mDirectory, name);
    }

    std::string mDirectory;
    std::set<std::string> mFiles;
};

void addCacheAttention(MNN::NetT& net, bool kvCache = true) {
    std::unique_ptr<MNN::OpT> op(new MNN::OpT);
    op->type = MNN::OpType_Attention;
    op->main.type = MNN::OpParameter_AttentionParam;
    op->main.value = new MNN::AttentionParamT;
    op->main.AsAttentionParam()->kv_cache = kvCache;
    net.oplists.emplace_back(std::move(op));
}

void addCacheLinearAttention(MNN::NetT& net, const char* type) {
    std::unique_ptr<MNN::OpT> op(new MNN::OpT);
    op->type = MNN::OpType_LinearAttention;
    op->main.type = MNN::OpParameter_LinearAttentionParam;
    op->main.value = new MNN::LinearAttentionParamT;
    op->main.AsLinearAttentionParam()->attn_type = type;
    net.oplists.emplace_back(std::move(op));
}

} // namespace
#endif

class PromptCacheFilesTest : public MNNTestCase {
public:
    bool run(int precision) override {
#if defined(__unix__) || defined(__APPLE__)
        PromptCacheFilesFixture files;
        MNNTEST_ASSERT(files.ready());
        MNN::NetT mixed;
        // Non-caching Attention must not consume a prefix-cache layer index.
        addCacheAttention(mixed, false);
        addCacheAttention(mixed);
        {
            using namespace MNN;
            Transformer::LlmAttentionState states;
            auto& layout = states.model;
            flatbuffers::FlatBufferBuilder builder;
            builder.Finish(Net::Pack(builder, &mixed));
            MNNTEST_ASSERT(!layout.load("", builder.GetBufferPointer(), 1));
            MNNTEST_ASSERT(!layout.inspected);
            MNNTEST_ASSERT(layout.load("", builder.GetBufferPointer(), builder.GetSize()));
            MNNTEST_ASSERT(states.supportsPrefix(1) && !states.needsReplayOnErase());
            MNNTEST_ASSERT(states.canVerify(ModuleContext(), false));
        }
        {
            using namespace MNN;
            NetT sparse;
            addCacheAttention(sparse);
            std::unique_ptr<OpT> indexer(new OpT);
            indexer->type = OpType_SparseAttentionIndexer;
            indexer->main.type = OpParameter_SparseAttentionIndexerParam;
            indexer->main.value = new SparseAttentionIndexerParamT;
            indexer->outputIndexes = {7};
            sparse.oplists.emplace_back(std::move(indexer));
            addCacheAttention(sparse);
            sparse.oplists.back()->main.AsAttentionParam()->has_token_indices = true;
            sparse.oplists.back()->inputIndexes = {0, 1, 2, 3, 7};
            flatbuffers::FlatBufferBuilder builder;
            builder.Finish(Net::Pack(builder, &sparse));
            Transformer::LlmAttentionState states;
            auto& layout = states.model;
            MNNTEST_ASSERT(layout.load("", builder.GetBufferPointer(), builder.GetSize()));
            MNNTEST_ASSERT(layout.hasSparseCache && layout.recurrentWriters == 0 && !states.supportsPrefix(2));
            MNNTEST_ASSERT(!states.needsReplayOnErase());
        }
        addCacheLinearAttention(mixed, "short_conv");
        addCacheLinearAttention(mixed, "gated_delta_rule");
        {
            using namespace MNN;
            Transformer::LlmAttentionState states;
            auto& layout = states.model;
            flatbuffers::FlatBufferBuilder builder;
            builder.Finish(Net::Pack(builder, &mixed));
            MNNTEST_ASSERT(layout.load("", builder.GetBufferPointer(), builder.GetSize()));
            MNNTEST_ASSERT(layout.recurrentWriters == 2 && !layout.hasSparseCache);
            MNNTEST_ASSERT(states.needsReplayOnErase());
            MNNTEST_ASSERT(states.supportsPrefix(3));
            MNNTEST_ASSERT(layout.requiresValueFile == std::vector<bool>({true, false, true}));
            MNNTEST_ASSERT(layout.hasShortConv && !states.canVerify(ModuleContext(), true));
        }
        MNNTEST_ASSERT(files.writeModel(mixed));

        // Cache payload sizes may differ across layers and between K and V.
        const size_t keySizes[] = {32, 7, 64};
        const size_t valueSizes[] = {48, 0, 96};
        for (int layer = 0; layer < 3; ++layer) {
            const auto base = "prefix_" + std::to_string(layer);
            MNNTEST_ASSERT(files.writeData(base + ".k", keySizes[layer]));
            if (valueSizes[layer] != 0) {
                MNNTEST_ASSERT(files.writeData(base + ".v", valueSizes[layer]));
            }
        }
        MNNTEST_ASSERT(!files.valid());
        MNNTEST_ASSERT(!files.publish({true, true, true}));
        MNNTEST_ASSERT(files.publish({true, false, true}));
        MNNTEST_ASSERT(files.valid());

        // Even a complete dense prefix cannot supply the history for a cached sparse layer.
        bool graphValid = true;
        addCacheAttention(mixed);
        mixed.oplists.back()->main.AsAttentionParam()->has_token_indices = true;
        MNNTEST_ASSERT(files.writeModel(mixed));
        MNNTEST_ASSERT(!files.valid(4, &graphValid) && !graphValid);
        // A shared reader uses its dense writer's files and does not allocate another file.
        mixed.oplists[1]->main.AsAttentionParam()->layer_index = 0;
        mixed.oplists.back()->main.AsAttentionParam()->kv_shared_layer_index = 0;
        MNNTEST_ASSERT(files.writeModel(mixed));
        MNNTEST_ASSERT(files.valid(3, &graphValid) && graphValid);
        mixed.oplists.pop_back();
        std::unique_ptr<MNN::OpT> indexer(new MNN::OpT);
        indexer->type = MNN::OpType_SparseAttentionIndexer;
        indexer->main.type = MNN::OpParameter_SparseAttentionIndexerParam;
        indexer->main.value = new MNN::SparseAttentionIndexerParamT;
        indexer->main.AsSparseAttentionIndexerParam()->kv_cache = true;
        mixed.oplists.emplace_back(std::move(indexer));
        MNNTEST_ASSERT(files.writeModel(mixed));
        MNNTEST_ASSERT(!files.valid(3, &graphValid) && !graphValid);
        mixed.oplists.back()->main.AsSparseAttentionIndexerParam()->kv_cache = false;
        MNNTEST_ASSERT(files.writeModel(mixed));
        MNNTEST_ASSERT(files.valid(3, &graphValid) && graphValid);
        mixed.oplists.pop_back();
        MNNTEST_ASSERT(files.writeModel(mixed));

        // Both files absent must fail independently for Attention and gated_delta_rule.
        // Restoring either one alone still leaves an invalid marker/data pair.
        for (int layer : {0, 2}) {
            const auto base = "prefix_" + std::to_string(layer);
            MNNTEST_ASSERT(files.remove(base + ".v"));
            MNNTEST_ASSERT(files.remove(base + "_sync.v"));
            MNNTEST_ASSERT(!files.valid());
            MNNTEST_ASSERT(files.writeData(base + ".v", valueSizes[layer]));
            MNNTEST_ASSERT(!files.valid());
            MNNTEST_ASSERT(files.writeData(base + "_sync.v", 0));
            MNNTEST_ASSERT(files.valid());
            MNNTEST_ASSERT(files.remove(base + ".v"));
            MNNTEST_ASSERT(!files.valid());
            MNNTEST_ASSERT(files.writeData(base + ".v", valueSizes[layer]));
            MNNTEST_ASSERT(files.valid());

            MNNTEST_ASSERT(files.writeData(base + ".v", 0));
            MNNTEST_ASSERT(!files.valid());
            MNNTEST_ASSERT(files.writeData(base + ".v", valueSizes[layer]));
            MNNTEST_ASSERT(files.valid());
        }

        // Every layer, including short_conv, needs nonempty K and its sync marker.
        for (int layer = 0; layer < 3; ++layer) {
            const auto base = "prefix_" + std::to_string(layer);
            MNNTEST_ASSERT(files.remove(base + ".k"));
            MNNTEST_ASSERT(!files.valid());
            MNNTEST_ASSERT(files.writeData(base + ".k", keySizes[layer]));
            MNNTEST_ASSERT(files.valid());
            MNNTEST_ASSERT(files.remove(base + "_sync.k"));
            MNNTEST_ASSERT(!files.valid());
            MNNTEST_ASSERT(files.writeData(base + "_sync.k", 0));
            MNNTEST_ASSERT(files.valid());
            MNNTEST_ASSERT(files.writeData(base + ".k", 0));
            MNNTEST_ASSERT(!files.valid());
            MNNTEST_ASSERT(files.writeData(base + ".k", keySizes[layer]));
            MNNTEST_ASSERT(files.valid());
        }

        // short_conv requires K only: stray V data, marker, or both are mismatches.
        MNNTEST_ASSERT(files.writeData("prefix_1.v", 17));
        MNNTEST_ASSERT(!files.valid());
        MNNTEST_ASSERT(files.writeData("prefix_1_sync.v", 0));
        MNNTEST_ASSERT(!files.valid());
        MNNTEST_ASSERT(files.remove("prefix_1.v"));
        MNNTEST_ASSERT(!files.valid());
        MNNTEST_ASSERT(files.remove("prefix_1_sync.v"));
        MNNTEST_ASSERT(files.valid());

        for (int count : {-1, 0, 2, 4}) {
            MNNTEST_ASSERT(!files.valid(count));
        }
        MNNTEST_ASSERT(files.valid());

        // Valid FlatBuffers can still describe unsupported cache layouts.
        for (const char* type : {"unknown_attention", ""}) {
            mixed.oplists.back()->main.AsLinearAttentionParam()->attn_type = type;
            MNNTEST_ASSERT(files.writeModel(mixed));
            MNNTEST_ASSERT(!files.valid());
            mixed.oplists.back()->main.AsLinearAttentionParam()->attn_type = "gated_delta_rule";
            MNNTEST_ASSERT(files.writeModel(mixed));
            MNNTEST_ASSERT(files.valid());
        }
        mixed.subgraphs.emplace_back(new MNN::SubGraphProtoT);
        MNNTEST_ASSERT(files.writeModel(mixed));
        MNNTEST_ASSERT(!files.valid());
        mixed.subgraphs.clear();
        MNNTEST_ASSERT(files.writeModel(mixed));
        MNNTEST_ASSERT(files.valid());

        for (auto type : {MNN::OpType_Attention, MNN::OpType_LinearAttention}) {
            std::unique_ptr<MNN::OpT> op(new MNN::OpT);
            op->type = type; // Missing the required parameter table.
            mixed.oplists.emplace_back(std::move(op));
            MNNTEST_ASSERT(files.writeModel(mixed));
            MNNTEST_ASSERT(!files.valid());
            mixed.oplists.pop_back();
            MNNTEST_ASSERT(files.writeModel(mixed));
            MNNTEST_ASSERT(files.valid());
        }
        MNN::NetT empty;
        MNNTEST_ASSERT(files.writeModel(empty));
        MNNTEST_ASSERT(!files.valid());
        MNNTEST_ASSERT(files.writeModel(mixed));
        MNNTEST_ASSERT(files.valid());

        // Exercise actual file loading and FlatBuffer verification, not just metadata.
        const unsigned char malformed[] = {0xff, 0xff, 0xff, 0x7f, 0, 0, 0, 0};
        MNNTEST_ASSERT(files.write("model.mnn", malformed, sizeof(malformed)));
        MNNTEST_ASSERT(!files.valid());
        MNNTEST_ASSERT(files.writeModel(mixed));
        MNNTEST_ASSERT(files.valid());
        MNNTEST_ASSERT(files.writeData("model.mnn", 0));
        MNNTEST_ASSERT(!files.valid());
        MNNTEST_ASSERT(files.writeModel(mixed));
        MNNTEST_ASSERT(files.valid());
        MNNTEST_ASSERT(files.remove("model.mnn"));
        MNNTEST_ASSERT(!files.valid());
        MNNTEST_ASSERT(files.writeModel(mixed));
        MNNTEST_ASSERT(files.valid());

        // Pure Attention also allows heterogeneous nonzero cache shapes/sizes.
        MNN::NetT attention;
        for (int layer = 0; layer < 3; ++layer) {
            addCacheAttention(attention);
        }
        MNNTEST_ASSERT(files.writeModel(attention));
        MNNTEST_ASSERT(!files.valid()); // Former short_conv layer now requires V.
        MNNTEST_ASSERT(files.writeData("prefix_1.v", 17));
        MNNTEST_ASSERT(!files.valid());
        MNNTEST_ASSERT(files.writeData("prefix_1_sync.v", 0));
        MNNTEST_ASSERT(files.valid());
#else
        MNN_PRINT("Skip op/prompt_cache_files: isolated fixtures require Unix mkdtemp\n");
#endif
        return true;
    }
};
MNNTestSuiteRegister(PromptCacheFilesTest, "op/prompt_cache_files");
