//
//  AttentionMaskTest.cpp
//  MNNTests
//

#ifdef MNN_BUILD_LLM
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "MNNTestSuite.h"
#include "llm/llm.hpp"

using namespace MNN::Transformer;

namespace {
// Serves one JSON as both runtime and model config, enough to build an Llm without loading a model.
class JsonResources : public LlmResources {
public:
    explicit JsonResources(const char* json) : mJson(json) {}
    Resource resource(const std::string& path) const override {
        Resource res;
        if (path == "config.json" || path == "llm_config.json") {
            res.data = reinterpret_cast<const uint8_t*>(mJson);
            res.size = ::strlen(mJson);
        }
        return res;
    }

private:
    const char* mJson;
};
} // namespace

// Older LFM3 and gpt-oss exports gather plane 0 (causal) or plane 1 (sliding) of the mask per layer.
class MixAttentionMaskTest : public MNNTestCase {
public:
    bool run(int precision) override {
        std::shared_ptr<LlmResources> res(
            new JsonResources(R"({"attention_mask": "float", "attention_type": "mix", "sliding_window": 2})"));
        std::unique_ptr<Llm, void (*)(Llm*)> llm(Llm::createLLM(res), Llm::destroy);
        MNNTEST_ASSERT(llm != nullptr);
        for (int seqLen : {1, 3}) {
            auto mask = llm->gen_attention_mask(seqLen);
            MNNTEST_ASSERT(mask.get() != nullptr &&
                           mask->getInfo()->dim == std::vector<int>({2, 1, 1, seqLen, seqLen}));
        }
        // Query 2 sees key 0 in the causal plane only, a window of 2 hides it.
        auto ptr = llm->gen_attention_mask(3)->readMap<float>();
        MNNTEST_ASSERT(ptr[2 * 3 + 0] == 0.0f && ptr[9 + 2 * 3 + 0] < -1e30f && ptr[9 + 2 * 3 + 1] == 0.0f);
        return true;
    }
};
MNNTestSuiteRegister(MixAttentionMaskTest, "llm/mix_attention_mask");
#endif // MNN_BUILD_LLM
