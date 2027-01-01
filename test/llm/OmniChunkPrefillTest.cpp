//
//  OmniChunkPrefillTest.cpp
//  MNNTests
//

#ifdef MNN_BUILD_LLM_OMNI
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "MNNTestSuite.h"
#include "MNN_generated.h"
#include "diskembedding.hpp"
#include "llm/llm.hpp"
#include "omni.hpp"

using namespace MNN;
using namespace MNN::Express;
using namespace MNN::Transformer;

namespace MNN {
namespace Transformer {

struct OmniChunkPrefillTestAccess {
    static std::shared_ptr<LlmConfig> config(Omni* omni) { return omni->mConfig; }
    static LlmContext* context(Omni* omni) { return omni->mContext.get(); }
    static void setDiskEmbedding(Omni* omni, std::shared_ptr<DiskEmbedding> embedding) {
        omni->mDiskEmbedding = std::move(embedding);
    }
    static void setModule(Omni* omni, const std::shared_ptr<Module>& module) { omni->mModule = module; }
    static void setExtraArgs(Omni* omni, const VARPS& args) { omni->mExtraArgs = args; }
    static VARPS& extraArgs(Omni* omni) { return omni->mExtraArgs; }
    static void setVisionEmbeddings(Omni* omni, const VARPS& features) { omni->mVisionEmbeddings = features; }
    static size_t visionQueueSize(Omni* omni) { return omni->mVisionEmbeddings.size(); }
    static size_t audioQueueSize(Omni* omni) { return omni->mAudioEmbeddings.size(); }
    static void setAudioEmbeddings(Omni* omni, const VARPS& features) { omni->mAudioEmbeddings = features; }
    static void setDeepStackEmbeddings(Omni* omni, const VARPS& features) { omni->mDeepStackEmbeddings = features; }
    static void setPositionIds(Omni* omni, const MropeInfo& positions) { omni->mPositionIds = positions; }
};

} // namespace Transformer
} // namespace MNN

namespace {

constexpr int kHidden = 8;
constexpr int kVisionPad = 151859;
constexpr int kAudioPad = 151646;
constexpr int kVocab = 16;
constexpr float kEps = 1e-5f;

uint16_t toBf16(float value) {
    uint32_t bits = 0;
    ::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

// Text token t embeds to 10 * t + d (bf16); encoder features start at 1000 so rows are distinguishable.
std::vector<uint16_t> makeTextTable() {
    std::vector<uint16_t> table(kVocab * kHidden);
    for (int t = 0; t < kVocab; ++t) {
        for (int d = 0; d < kHidden; ++d) {
            table[t * kHidden + d] = toBf16(static_cast<float>(10 * t + d));
        }
    }
    return table;
}

const char* const kConfig =
    "{\"hidden_size\": 8, \"is_visual\": true, \"is_mrope\": true, \"mrope_axes\": 3,"
    " \"has_deepstack\": false, \"embedding_file\": \"embeddings_bf16.bin\"}";
const char* const kDeepStackConfig =
    "{\"hidden_size\": 8, \"is_visual\": true, \"is_mrope\": true, \"mrope_axes\": 3,"
    " \"has_deepstack\": true, \"embedding_file\": \"embeddings_bf16.bin\"}";

class MemoryResources : public LlmResources {
public:
    MemoryResources(const char* config, std::shared_ptr<std::vector<uint16_t>> table)
        : mConfig(config), mTable(std::move(table)) {}
    Resource resource(const std::string& path) const override {
        Resource res;
        if (path == "config.json" || path == "llm_config.json") {
            res.data = reinterpret_cast<const uint8_t*>(mConfig);
            res.size = ::strlen(mConfig);
        } else if (path == "embeddings_bf16.bin") {
            res.data = reinterpret_cast<const uint8_t*>(mTable->data());
            res.size = mTable->size() * sizeof(uint16_t);
        }
        return res;
    }

private:
    const char* mConfig;
    std::shared_ptr<std::vector<uint16_t>> mTable;
};

struct OmniDeleter {
    void operator()(Omni* omni) const { Llm::destroy(omni); }
};
using OmniPtr = std::unique_ptr<Omni, OmniDeleter>;

OmniPtr makeOmni(const char* config) {
    std::shared_ptr<std::vector<uint16_t>> table(new std::vector<uint16_t>(makeTextTable()));
    std::shared_ptr<LlmResources> resources(new MemoryResources(config, table));
    OmniPtr omni(static_cast<Omni*>(Llm::createLLM(resources)));
    if (omni.get() != nullptr) {
        OmniChunkPrefillTestAccess::setDiskEmbedding(
            omni.get(), std::make_shared<DiskEmbedding>(OmniChunkPrefillTestAccess::config(omni.get())));
        OmniChunkPrefillTestAccess::context(omni.get())->status = LlmStatus::RUNNING;
    }
    return omni;
}

// {rows, 1, kHidden} feature: row r, dim d = base + 10 * r + d.
VARP makeFeature(int rows, float base) {
    VARP feature = _Input({rows, 1, kHidden}, NCHW);
    float* ptr = feature->writeMap<float>();
    for (int r = 0; r < rows; ++r) {
        for (int d = 0; d < kHidden; ++d) {
            ptr[r * kHidden + d] = base + 10.0f * r + d;
        }
    }
    return feature;
}

// {planes, rows, kHidden} deepstack feature: [p][r][d] = base + 100 * p + 10 * r + d.
VARP makeDeepStackFeature(int rows, int planes, float base) {
    VARP feature = _Input({planes, rows, kHidden}, NCHW);
    float* ptr = feature->writeMap<float>();
    for (int p = 0; p < planes; ++p) {
        for (int r = 0; r < rows; ++r) {
            for (int d = 0; d < kHidden; ++d) {
                ptr[(p * rows + r) * kHidden + d] = base + 100.0f * p + 10.0f * r + d;
            }
        }
    }
    return feature;
}

bool readFloats(VARP var, std::vector<float>& values, std::vector<int>& dims) {
    values.clear();
    dims.clear();
    if (var.get() == nullptr || var->getInfo() == nullptr || var->getInfo()->size <= 0) {
        return false;
    }
    dims = var->getInfo()->dim;
    const float* ptr = var->readMap<float>();
    if (ptr == nullptr) {
        return false;
    }
    values.assign(ptr, ptr + var->getInfo()->size);
    return true;
}

// value[d] == base + 10 * row + d (row = -1 checks a zero row).
bool matchRow(const std::vector<float>& values, int position, float base, int row) {
    const size_t offset = static_cast<size_t>(position) * kHidden;
    if (offset + kHidden > values.size()) {
        return false;
    }
    for (int d = 0; d < kHidden; ++d) {
        const float want = row < 0 ? 0.0f : base + 10.0f * row + d;
        if (std::fabs(values[offset + d] - want) > kEps) {
            return false;
        }
    }
    return true;
}

// Feeds `ids` through embedding() in the given block sizes, advancing all_seq_len like
// Llm::generateTokens does after each generate(input_embeds, 0).
bool runBlocks(Omni* omni, const std::vector<int>& ids, const std::vector<int>& blocks,
               std::vector<std::vector<float>>& outBlocks, std::vector<std::pair<size_t, size_t>>* queues = nullptr) {
    outBlocks.clear();
    if (queues != nullptr) {
        queues->clear();
    }
    int start = 0;
    for (size_t b = 0; b < blocks.size(); ++b) {
        const int length = blocks[b];
        if (start + length > static_cast<int>(ids.size())) {
            return false;
        }
        std::vector<int> chunk(ids.begin() + start, ids.begin() + start + length);
        VARP out = omni->embedding(chunk);
        if (out.get() == nullptr || OmniChunkPrefillTestAccess::context(omni)->status == LlmStatus::INTERNAL_ERROR) {
            MNN_ERROR("chunked prefill: embedding failed at block %zu (tokens %d..%d)\n", b, start, start + length - 1);
            return false;
        }
        std::vector<float> values;
        std::vector<int> dims;
        if (!readFloats(out, values, dims) || dims != std::vector<int>({length, 1, kHidden})) {
            MNN_ERROR("chunked prefill: block %zu returned an unexpected embedding shape\n", b);
            return false;
        }
        outBlocks.push_back(std::move(values));
        if (queues != nullptr) {
            queues->push_back(std::make_pair(OmniChunkPrefillTestAccess::visionQueueSize(omni),
                                             OmniChunkPrefillTestAccess::audioQueueSize(omni)));
        }
        OmniChunkPrefillTestAccess::context(omni)->all_seq_len += length;
        start += length;
    }
    return start == static_cast<int>(ids.size());
}

std::vector<float> flatten(const std::vector<std::vector<float>>& blocks) {
    std::vector<float> all;
    for (const auto& block : blocks) {
        all.insert(all.end(), block.begin(), block.end());
    }
    return all;
}

bool closeEnough(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(a[i] - b[i]) > kEps) {
            return false;
        }
    }
    return true;
}

class OmniChunkPrefillEmbeddingTest : public MNNTestCase {
public:
    bool run(int precision) override {
        const std::vector<int> ids = {10, 11,         kVisionPad, kVisionPad, kVisionPad, kVisionPad,
                                      12, kVisionPad, kVisionPad, kVisionPad, 13,         14};
        const std::vector<int> blocks = {4, 5, 3};
        OmniPtr full = makeOmni(kConfig);
        OmniPtr chunked = makeOmni(kConfig);
        MNNTEST_ASSERT(full.get() != nullptr && chunked.get() != nullptr);
        for (Omni* omni : {full.get(), chunked.get()}) {
            OmniChunkPrefillTestAccess::setVisionEmbeddings(omni, {makeFeature(4, 1000.0f), makeFeature(3, 2000.0f)});
        }

        std::vector<float> ref;
        std::vector<int> refDims;
        MNNTEST_ASSERT(readFloats(full->embedding(ids), ref, refDims));
        MNNTEST_ASSERT(refDims == std::vector<int>({12, 1, kHidden}));
        for (int r = 0; r < 4; ++r) {
            MNNTEST_ASSERT(matchRow(ref, 2 + r, 1000.0f, r));
        }
        for (int r = 0; r < 3; ++r) {
            MNNTEST_ASSERT(matchRow(ref, 7 + r, 2000.0f, r));
        }
        MNNTEST_ASSERT(matchRow(ref, 0, 100.0f, 0) && matchRow(ref, 6, 120.0f, 0));

        std::vector<std::vector<float>> gotBlocks;
        MNNTEST_ASSERT(runBlocks(chunked.get(), ids, blocks, gotBlocks));
        MNNTEST_ASSERT(closeEnough(flatten(gotBlocks), ref));
        MNNTEST_ASSERT(OmniChunkPrefillTestAccess::visionQueueSize(chunked.get()) == 0);
        MNNTEST_ASSERT(OmniChunkPrefillTestAccess::audioQueueSize(chunked.get()) == 0);
        return true;
    }
};
MNNTestSuiteRegister(OmniChunkPrefillEmbeddingTest, "llm/omni_chunk_prefill_embedding");

// Block 0 finishes the first vision feature with one still queued; an audio feature then
// straddles the next block boundary. Queues must survive until the last placeholder is consumed.
class OmniChunkPrefillDeferredTest : public MNNTestCase {
public:
    bool run(int precision) override {
        const std::vector<int> ids = {10,        kVisionPad, kVisionPad, 11,         12,         kAudioPad, kAudioPad,
                                      kAudioPad, kAudioPad,  kVisionPad, kVisionPad, kVisionPad, 13,        14};
        const std::vector<int> blocks = {4, 3, 7};
        OmniPtr full = makeOmni(kConfig);
        OmniPtr chunked = makeOmni(kConfig);
        MNNTEST_ASSERT(full.get() != nullptr && chunked.get() != nullptr);
        for (Omni* omni : {full.get(), chunked.get()}) {
            OmniChunkPrefillTestAccess::setVisionEmbeddings(omni, {makeFeature(2, 1000.0f), makeFeature(3, 2000.0f)});
            OmniChunkPrefillTestAccess::setAudioEmbeddings(omni, {makeFeature(4, 3000.0f)});
        }

        std::vector<float> ref;
        std::vector<int> refDims;
        MNNTEST_ASSERT(readFloats(full->embedding(ids), ref, refDims));
        MNNTEST_ASSERT(refDims == std::vector<int>({14, 1, kHidden}));
        MNNTEST_ASSERT(matchRow(ref, 1, 1000.0f, 0) && matchRow(ref, 2, 1000.0f, 1));
        MNNTEST_ASSERT(matchRow(ref, 5, 3000.0f, 0) && matchRow(ref, 8, 3000.0f, 3));
        MNNTEST_ASSERT(matchRow(ref, 11, 2000.0f, 2));

        std::vector<std::vector<float>> gotBlocks;
        std::vector<std::pair<size_t, size_t>> queues;
        MNNTEST_ASSERT(runBlocks(chunked.get(), ids, blocks, gotBlocks, &queues));
        MNNTEST_ASSERT(queues.size() == 3);
        MNNTEST_ASSERT(queues[0] == std::make_pair(size_t(2), size_t(1)));
        MNNTEST_ASSERT(queues[1] == std::make_pair(size_t(2), size_t(1)));
        MNNTEST_ASSERT(queues[2] == std::make_pair(size_t(0), size_t(0)));
        MNNTEST_ASSERT(matchRow(gotBlocks[0], 1, 1000.0f, 0) && matchRow(gotBlocks[0], 2, 1000.0f, 1));
        MNNTEST_ASSERT(matchRow(gotBlocks[1], 1, 3000.0f, 0) && matchRow(gotBlocks[1], 2, 3000.0f, 1));
        MNNTEST_ASSERT(matchRow(gotBlocks[2], 0, 3000.0f, 2) && matchRow(gotBlocks[2], 1, 3000.0f, 3));
        MNNTEST_ASSERT(matchRow(gotBlocks[2], 2, 2000.0f, 0) && matchRow(gotBlocks[2], 4, 2000.0f, 2));
        MNNTEST_ASSERT(closeEnough(flatten(gotBlocks), ref));
        return true;
    }
};
MNNTestSuiteRegister(OmniChunkPrefillDeferredTest, "llm/omni_chunk_prefill_deferred");

class OmniChunkPrefillRejectTest : public MNNTestCase {
public:
    bool run(int precision) override {
        // More placeholders than the encoder feature provides, even within one call.
        {
            OmniPtr omni = makeOmni(kConfig);
            MNNTEST_ASSERT(omni.get() != nullptr);
            OmniChunkPrefillTestAccess::setVisionEmbeddings(omni.get(), {makeFeature(2, 1000.0f)});
            VARP out = omni->embedding({kVisionPad, kVisionPad, kVisionPad, kVisionPad});
            MNNTEST_ASSERT(out.get() == nullptr);
            MNNTEST_ASSERT(OmniChunkPrefillTestAccess::context(omni.get())->status == LlmStatus::INTERNAL_ERROR);
        }
        // Feature cut short by a non-placeholder token inside the prompt.
        {
            OmniPtr omni = makeOmni(kConfig);
            MNNTEST_ASSERT(omni.get() != nullptr);
            OmniChunkPrefillTestAccess::setVisionEmbeddings(omni.get(), {makeFeature(3, 1000.0f)});
            VARP out = omni->embedding({kVisionPad, kVisionPad, 10});
            MNNTEST_ASSERT(out.get() == nullptr);
            MNNTEST_ASSERT(OmniChunkPrefillTestAccess::context(omni.get())->status == LlmStatus::INTERNAL_ERROR);
        }
        return true;
    }
};
MNNTestSuiteRegister(OmniChunkPrefillRejectTest, "llm/omni_chunk_prefill_reject");

class OmniChunkPrefillDeepStackTest : public MNNTestCase {
public:
    bool run(int precision) override {
        const std::vector<int> ids = {10,        kVisionPad, kVisionPad, 11,         12,         kAudioPad, kAudioPad,
                                      kAudioPad, kAudioPad,  kVisionPad, kVisionPad, kVisionPad, 13,        14};
        const std::vector<int> blocks = {4, 3, 7};
        const int total = static_cast<int>(ids.size());
        OmniPtr full = makeOmni(kDeepStackConfig);
        OmniPtr chunked = makeOmni(kDeepStackConfig);
        MNNTEST_ASSERT(full.get() != nullptr && chunked.get() != nullptr);
        prepare(full.get());
        prepare(chunked.get());

        VARP refVar = full->embedding(ids);
        MNNTEST_ASSERT(refVar.get() != nullptr);
        MNNTEST_ASSERT(OmniChunkPrefillTestAccess::extraArgs(full.get()).size() == 1);
        std::vector<float> ref, stitched(static_cast<size_t>(3 * total * kHidden), -1.0f);
        std::vector<int> refDims;
        MNNTEST_ASSERT(readFloats(OmniChunkPrefillTestAccess::extraArgs(full.get())[0], ref, refDims));
        MNNTEST_ASSERT(refDims == std::vector<int>({3, total, kHidden}));
        // Columns 0, 3-4, 5-8 (audio), 12-13 carry zero deepstack rows; vision planes carry slices.
        MNNTEST_ASSERT(matchDeepStack(ref, total, 0, -1, 0.0f));
        MNNTEST_ASSERT(matchDeepStack(ref, total, 1, 0, 10000.0f) && matchDeepStack(ref, total, 2, 1, 10000.0f));
        MNNTEST_ASSERT(matchDeepStack(ref, total, 5, -1, 0.0f));
        MNNTEST_ASSERT(matchDeepStack(ref, total, 9, 0, 20000.0f) && matchDeepStack(ref, total, 11, 2, 20000.0f));

        int start = 0;
        for (size_t b = 0; b < blocks.size(); ++b) {
            const int length = blocks[b];
            std::vector<int> chunk(ids.begin() + start, ids.begin() + start + length);
            VARP out = chunked->embedding(chunk);
            MNNTEST_ASSERT(out.get() != nullptr);
            MNNTEST_ASSERT(OmniChunkPrefillTestAccess::context(chunked.get())->status != LlmStatus::INTERNAL_ERROR);
            MNNTEST_ASSERT(OmniChunkPrefillTestAccess::extraArgs(chunked.get()).size() == 1);
            std::vector<float> slice;
            std::vector<int> dims;
            MNNTEST_ASSERT(readFloats(OmniChunkPrefillTestAccess::extraArgs(chunked.get())[0], slice, dims));
            MNNTEST_ASSERT(dims == std::vector<int>({3, length, kHidden}));
            for (int p = 0; p < 3; ++p) {
                for (int c = 0; c < length * kHidden; ++c) {
                    stitched[(static_cast<size_t>(p) * total + start) * kHidden + c] =
                        slice[static_cast<size_t>(p) * length * kHidden + c];
                }
            }
            OmniChunkPrefillTestAccess::context(chunked.get())->all_seq_len += length;
            start += length;
        }
        MNNTEST_ASSERT(start == total);
        MNNTEST_ASSERT(closeEnough(stitched, ref));
        return true;
    }

private:
    static bool matchDeepStack(const std::vector<float>& values, int columns, int column, int row, float base) {
        for (int p = 0; p < 3; ++p) {
            const size_t offset = (static_cast<size_t>(p) * columns + column) * kHidden;
            for (int d = 0; d < kHidden; ++d) {
                const float want = row < 0 ? 0.0f : base + 100.0f * p + 10.0f * row + d;
                if (std::fabs(values[offset + d] - want) > kEps) {
                    return false;
                }
            }
        }
        return true;
    }

    static void prepare(Omni* omni) {
        auto shape = _Const(std::vector<int>{3, 1, 1}.data(), {3}, NCHW, halide_type_of<int>());
        OmniChunkPrefillTestAccess::setExtraArgs(omni, {_Fill(shape, _Scalar<float>(0.0f))});
        OmniChunkPrefillTestAccess::setVisionEmbeddings(omni, {makeFeature(2, 1000.0f), makeFeature(3, 2000.0f)});
        OmniChunkPrefillTestAccess::setAudioEmbeddings(omni, {makeFeature(4, 3000.0f)});
        OmniChunkPrefillTestAccess::setDeepStackEmbeddings(
            omni, {makeDeepStackFeature(2, 3, 10000.0f), makeDeepStackFeature(3, 3, 20000.0f)});
    }
};
MNNTestSuiteRegister(OmniChunkPrefillDeepStackTest, "llm/omni_chunk_prefill_deepstack");

// Minimal graph whose third input is {3, 1, seq}; only the input signature is read.
std::shared_ptr<Module> makePositionModule() {
    flatbuffers::FlatBufferBuilder builder;
    const std::vector<std::vector<int>> dims = {{1, 1, 4}, {1, 1, 4}, {3, 1, 4}};
    const std::vector<std::string> names = {"hidden", "mask", "position"};
    std::vector<flatbuffers::Offset<Op>> ops;
    std::vector<flatbuffers::Offset<flatbuffers::String>> tensorNames;
    for (int i = 0; i < 3; ++i) {
        InputBuilder input(builder);
        input.add_dims(builder.CreateVector(dims[i]));
        input.add_dtype(DataType_DT_INT32);
        input.add_dformat(MNN_DATA_FORMAT_NCHW);
        auto inputOffset = input.Finish();
        OpBuilder op(builder);
        op.add_type(OpType_Input);
        op.add_main_type(OpParameter_Input);
        op.add_main(inputOffset.Union());
        op.add_outputIndexes(builder.CreateVector(std::vector<int>{i}));
        ops.push_back(op.Finish());
        tensorNames.push_back(builder.CreateString(names[i]));
    }
    NetBuilder net(builder);
    net.add_oplists(builder.CreateVector(ops));
    net.add_tensorName(builder.CreateVector(tensorNames));
    net.add_tensorNumber(3);
    net.add_outputName(
        builder.CreateVector(std::vector<flatbuffers::Offset<flatbuffers::String>>{builder.CreateString("position")}));
    builder.Finish(net.Finish());
    return std::shared_ptr<Module>(
        Module::load({"hidden", "mask", "position"}, {"position"}, builder.GetBufferPointer(), builder.GetSize()));
}

class OmniChunkPrefillPositionTest : public MNNTestCase {
public:
    bool run(int precision) override {
        std::shared_ptr<Module> module = makePositionModule();
        MNNTEST_ASSERT(module.get() != nullptr);
        const auto* info = module->getInfo();
        MNNTEST_ASSERT(info != nullptr && info->inputs.size() == 3);
        MNNTEST_ASSERT(info->inputs[2].dim == std::vector<int>({3, 1, 4}));

        // Non-affine 2x2 spatial grid over an image span so wrong index + offset cannot cancel out.
        const std::vector<std::vector<int>> expected = {
            {0, 1, 2, 2, 2, 2, 3, 4},
            {0, 1, 0, 0, 1, 1, 2, 3},
            {0, 1, 0, 1, 0, 1, 4, 5},
        };
        MropeInfo positions;
        for (int i = 0; i < 8; ++i) {
            positions.push_back(expected[0][i], expected[1][i], expected[2][i], 100 + i);
        }
        OmniPtr full = makeOmni(kConfig);
        OmniPtr chunked = makeOmni(kConfig);
        MNNTEST_ASSERT(full.get() != nullptr && chunked.get() != nullptr);
        for (Omni* omni : {full.get(), chunked.get()}) {
            OmniChunkPrefillTestAccess::setModule(omni, module);
            OmniChunkPrefillTestAccess::setPositionIds(omni, positions);
        }

        MNNTEST_ASSERT(readPositions(full.get(), 0, 8) == expected);

        const std::vector<int> blocks = {3, 3, 2};
        std::vector<std::vector<int>> got(3, std::vector<int>(8, -1));
        int start = 0;
        for (int length : blocks) {
            std::vector<std::vector<int>> block = readPositions(chunked.get(), start, length);
            MNNTEST_ASSERT(!block.empty());
            for (int axis = 0; axis < 3; ++axis) {
                for (int i = 0; i < length; ++i) {
                    got[axis][start + i] = block[axis][i];
                }
            }
            start += length;
        }
        if (got != expected) {
            MNN_ERROR(
                "chunked positions mismatch: axis0 got {%d,%d,%d,%d,%d,%d,%d,%d}, expected {%d,%d,%d,%d,%d,%d,%d,%d}\n",
                got[0][0], got[0][1], got[0][2], got[0][3], got[0][4], got[0][5], got[0][6], got[0][7], expected[0][0],
                expected[0][1], expected[0][2], expected[0][3], expected[0][4], expected[0][5], expected[0][6],
                expected[0][7]);
            MNN_ERROR(
                "chunked positions mismatch: axis1 got {%d,%d,%d,%d,%d,%d,%d,%d}, expected {%d,%d,%d,%d,%d,%d,%d,%d}\n",
                got[1][0], got[1][1], got[1][2], got[1][3], got[1][4], got[1][5], got[1][6], got[1][7], expected[1][0],
                expected[1][1], expected[1][2], expected[1][3], expected[1][4], expected[1][5], expected[1][6],
                expected[1][7]);
            MNN_ERROR(
                "chunked positions mismatch: axis2 got {%d,%d,%d,%d,%d,%d,%d,%d}, expected {%d,%d,%d,%d,%d,%d,%d,%d}\n",
                got[2][0], got[2][1], got[2][2], got[2][3], got[2][4], got[2][5], got[2][6], got[2][7], expected[2][0],
                expected[2][1], expected[2][2], expected[2][3], expected[2][4], expected[2][5], expected[2][6],
                expected[2][7]);
            return false;
        }

        // Prompt-cache partial prefill keeps the first 5 tokens and evaluates tokens 5..7.
        const std::vector<std::vector<int>> tail = readPositions(chunked.get(), 5, 3);
        MNNTEST_ASSERT(tail.size() == 3);
        for (int axis = 0; axis < 3; ++axis) {
            MNNTEST_ASSERT((tail[axis] == std::vector<int>{expected[axis][5], expected[axis][6], expected[axis][7]}));
        }

        // Text-only prompts (empty mPositionIds) still delegate to Llm::gen_position_ids.
        OmniPtr textOnly = makeOmni(kConfig);
        MNNTEST_ASSERT(textOnly.get() != nullptr);
        OmniChunkPrefillTestAccess::setModule(textOnly.get(), module);
        std::vector<std::vector<int>> textPos = readPositions(textOnly.get(), 6, 4);
        MNNTEST_ASSERT(textPos.size() == 3);
        for (int axis = 0; axis < 3; ++axis) {
            MNNTEST_ASSERT((textPos[axis] == std::vector<int>{6, 7, 8, 9}));
        }
        return true;
    }

private:
    static std::vector<std::vector<int>> readPositions(Omni* omni, int allSeqLen, int seqLen) {
        LlmContext* ctx = OmniChunkPrefillTestAccess::context(omni);
        ctx->all_seq_len = allSeqLen;
        ctx->gen_seq_len = 0;
        VARP var = omni->gen_position_ids(seqLen);
        if (var.get() == nullptr || var->getInfo() == nullptr || var->getInfo()->dim != std::vector<int>({3, seqLen})) {
            return {};
        }
        const int* ptr = var->readMap<int>();
        if (ptr == nullptr) {
            return {};
        }
        std::vector<std::vector<int>> matrix(3);
        for (int axis = 0; axis < 3; ++axis) {
            matrix[axis].assign(ptr + axis * seqLen, ptr + axis * seqLen + seqLen);
        }
        return matrix;
    }
};
MNNTestSuiteRegister(OmniChunkPrefillPositionTest, "llm/omni_chunk_prefill_position");

} // namespace

#endif // MNN_BUILD_LLM_OMNI
